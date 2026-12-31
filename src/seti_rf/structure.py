"""Optional waveform measurements on synchronized, channelized IQ windows.

These are hypotheses about signal structure. They never authorize rejection.
"""
import numpy as np
from scipy.fft import fft, ifft, next_fast_len
from scipy.signal import find_peaks

from .voltage import LookupStatus


def _acf(x):
    n = next_fast_len(2 * len(x))
    r = abs(ifft(abs(fft(x, n)) ** 2))
    return r[:len(x)] / r[0]


def _sweep(x, fs, acf, delays=(19, 37, 61)):
    # Repetition and a consistent signed beat at three delays.
    n = len(x)
    lo, hi = max(4, round(.010 * fs)), min(n // 3, round(.20 * fs))
    if hi <= lo or acf[lo:hi].max() < .08:
        return None
    lag = int(lo + np.argmax(acf[lo:hi]))
    # Propagation can make a multiple of the cycle the strongest peak.
    # Prefer an earlier divisor only if it rises above the local floor.
    for divisor in range(lag//lo, 1, -1):
        center = round(lag/divisor)
        candidate = center-2 + int(np.argmax(acf[center-2:center+3]))
        floor = np.median(acf[max(1, center-12):center+13])
        if candidate >= lo and acf[candidate] > max(.55*acf[lag], floor+.05):
            lag = candidate
            break
    estimates = []
    for delay in delays:
        beat = abs(fft(x[delay:] * x[:-delay].conj(), n))
        beat[:12] = beat[-11:] = 0
        k = int(beat.argmax())
        if beat[k] <= 7 * np.median(beat) or abs(k - n/2) < 2:
            return None
        estimates.append((k if k < n/2 else k-n) * fs**2 / (n * delay))
    rate = float(np.median(estimates))
    # A short duty cycle broadens each beat. Its largest bin may snap
    # to a neighboring repetition harmonic, especially at the shortest lag.
    if any(abs(v-rate) > min(.30*abs(rate), max(.15*abs(rate), fs**2/(2*lag*d)))
           for v, d in zip(estimates, delays)):
        return None
    span = abs(rate) * lag / fs
    # Require at least four resolvable Fourier bins per cycle. Keying
    # edges can yield consistent beats without a resolved sweep.
    if span * lag/fs < 4:
        return None
    # A receiver may capture only a short part of a much wider sweep.
    # In that case the extrapolated span exceeds the receiver bandwidth.
    return dict(slope_hz_s=rate, period_s=lag/fs, direction="up" if rate > 0 else "down",
                full_period_span_hz=span, correlation=float(acf[lag]),
                exceeds_band=bool(span > fs))


def _comb(x, fs, power):
    # Look for persistent peaks, then fit an unconstrained arithmetic grid.
    n = len(x)
    p = np.fft.fftshift(power)
    peaks = find_peaks(p, height=max(32*np.median(p), 1e-8*p.max()), distance=4)[0]
    # A keyed tone has many weak, regularly spaced side lobes. Require
    # six persistent lines within 12 dB of the strongest component.
    peaks = peaks[p[peaks] >= p.max() * 10**(-1.2)]
    if len(peaks) < 6:
        return None
    # A raised band of random PSK energy is not a group of isolated lines.
    neighborhood = (peaks[:, None]+np.arange(-12, 13)) % n
    peaks = peaks[p[peaks] > 16*np.median(p[neighborhood], axis=1)]
    peaks = np.sort(peaks[np.argsort(p[peaks])[-48:]])
    for half in (x[:n//2], x[n//2:]):
        q = np.fft.fftshift(abs(fft(half, n))**2)
        peaks = peaks[q[peaks] > 9*np.median(q)]
    if len(peaks) < 6:
        return None
    best = None
    for i, start in enumerate(peaks[:-5]):
        for stop in peaks[i+5:]:
            step = (stop-start)/5
            if step < 8:
                continue
            order = np.rint((peaks-start)/step)
            keep = abs(peaks-start-order*step) <= 1.25
            if keep.sum() < 6:
                continue
            k = order[keep]
            if len(k) < .7 * (np.ptp(k)+1):
                continue
            if best is None or len(k) > len(best[0]):
                best = k, peaks[keep]
    if best is None:
        return None
    k, bins = best
    step, origin = np.polyfit(k, bins, 1)
    residual = float(np.max(abs(bins-origin-step*k)))
    if residual > 1.25:
        return None
    return dict(spacing_hz=float(step*fs/n), teeth=len(k),
                first_offset_hz=float((origin+min(k)*step-n//2)*fs/n),
                max_error_hz=residual*fs/n)


def _ofdm(x, fs, acf):
    # A prefix repeats only at a particular phase of the symbol clock.
    # Search integer useful lengths, including non-powers of two.
    n = len(x)
    stop = min(1024, n//20)
    peaks = find_peaks(acf[:stop+2], height=max(.018, 2.5/np.sqrt(n)))[0]
    peaks = peaks[(peaks >= 16) & (peaks <= stop)]
    # Reject concentrated transients and periodic waveforms. Prefix copies
    # are local to each symbol, with independent data in adjacent symbols.
    if acf[1] > .3 or np.max(abs(x)**2) > 50 or np.max(acf[16:n//3]) > .35:
        return None
    candidates = set(peaks[np.argsort(acf[peaks])[-6:]])
    candidates.update(i for i in (32, 64, 96, 128, 192, 256, 512, 1024)
                      if i <= stop and acf[i] > 1/np.sqrt(n))
    best = None
    for useful in sorted(candidates):
        lag = int(useful)
        product = x[lag:] * x[:-lag].conj()
        for divisor in (4, 8, 16, 32):
            cp = round(lag/divisor)
            if cp < 4:
                continue
            length = lag+cp
            count = len(product)//length
            if count < 16 or acf[length] > max(.05, 4/np.sqrt(n)):
                continue
            rows = product[:count*length].reshape(count, length)
            # Fold alternating symbols separately. The peak must persist.
            def contrast(part):
                profile = part.mean(axis=0)
                sums = np.cumsum(np.r_[0, profile, profile[:cp-1]])
                inside = (sums[cp:]-sums[:-cp])/cp
                outside = (profile.sum()-cp*inside)/lag
                return inside-outside
            a, b = contrast(rows[::2]), contrast(rows[1::2])
            phase = int(abs(a+b).argmax())
            score = min(abs(a[phase]), (a[phase].conj()*b[phase]).real/max(abs(a[phase]), 1e-15))
            if score <= max(.08, 3.4/np.sqrt((count//2)*cp)) or (best and score <= best["contrast"]):
                continue
            # Compare across symbols, allowing colored data within a symbol.
            copies = rows[:, (phase+np.arange(cp)) % length].mean(axis=1)
            if abs(copies.mean()) > 5 * copies.std() / np.sqrt(count):
                best = dict(useful_samples=lag, prefix_samples=cp, symbol_s=length/fs,
                            spacing_hz=fs/lag, contrast=float(score))
    return best


def measure_structure(samples, sample_rate_hz):
    """Measure one 4096–262144 sample complex window, already tuned to the candidate.

    Sweep span assumes a full duty cycle. The OFDM probe tests integer guard
    lengths nearest 1/4, 1/8, 1/16 and 1/32 of the useful symbol.
    """
    x = np.asarray(samples)
    fs = float(sample_rate_hz)
    if (x.ndim != 1 or not np.iscomplexobj(x) or not 4096 <= len(x) <= 262144
            or not np.isfinite(fs) or fs <= 0 or not np.isfinite(x).all()):
        raise ValueError("expected 4096–262144 finite complex samples and a positive finite rate")
    x = x.astype(np.complex128)
    scale = np.max(abs(x))
    if not np.isfinite(scale) or not scale:
        raise ValueError("expected finite nonzero input power")
    x /= scale
    x /= np.sqrt(np.mean(abs(x)**2))
    acf = _acf(x)
    spectrum = fft(x)
    power = abs(spectrum)**2
    raw = _sweep(x, fs, acf)
    if raw is None and acf[1] > .3 and power.max() < .04*power.sum():
        # Shorter delays keep fast, partially observed sweeps below Nyquist.
        raw = _sweep(x, fs, acf, (4, 8, 12))
    comb = _comb(x, fs, power) if raw is None else None
    retry = None
    if raw is None and (not comb or power.max() > .35*power.sum()):
        # Limit cleaning to exceptionally strong stationary bins. Removing
        # every above-noise line can destroy the sweep's own harmonics.
        lines = power > max(35*np.median(power), .004*power.sum())
        if lines.any():
            mask = np.logical_or.reduce([np.roll(lines, k) for k in range(-2, 3)])
            spectrum[mask] = 0
            clean = ifft(spectrum)
            if np.mean(abs(clean)**2) > .01:
                retry = _sweep(clean, fs, _acf(clean))
                if retry:
                    comb = None
    # Repetition produces harmonics and spurious cyclic-prefix peaks.
    ofdm = None if raw or retry or comb else _ofdm(x, fs, acf)
    return {"sweep": raw, "masked_sweep": retry, "comb": comb, "ofdm": ofdm}


def probe_structure(cutout):
    """Measure structure in the requested physical band, preserving native timing."""
    req = cutout.request
    stream = req.stream
    fs = stream.sample_rate_hz
    x = cutout.samples
    if x.ndim != 1 or not np.iscomplexobj(x) or not 4096 <= len(x) <= 262144:
        raise ValueError("structure probe needs 4096–262144 complex samples")
    width = req.high_hz - req.low_hz
    center = req.low_hz + width/2 - stream.center_hz
    if not 0 < width <= fs or abs(center)+width/2 > fs/2:
        raise ValueError("candidate must occupy a nonempty band inside the stream")
    if not np.isfinite(x).all():
        raise ValueError("nonfinite IQ samples")
    if stream.sideband < 0:
        x = x.conj()
    if width < fs:
        x = x*np.exp(-2j*np.pi*center*np.arange(len(x))/fs)
        spectrum = fft(x)
        spectrum[abs(np.fft.fftfreq(len(x), 1/fs)) > width/2] = 0
        filtered = ifft(spectrum)
        if np.linalg.norm(filtered) < 1e-10*np.linalg.norm(x):
            raise ValueError("no measurable energy in requested band")
        x = filtered
    return measure_structure(x, fs)


def compare_structure(target, reference):
    """Compare features of beams or stations on a caller-aligned observation clock.

    Station IDs occupy the beam field. Align timing and frequency beforehand.
    None means unavailable. A matching grid or rate alone cannot identify a source.
    """
    a, b = target.request, reference.request

    def key(r):
        return (r.stream.observation, r.stream.polarization, r.stream.sample_rate_hz,
                r.first_sample, r.stop_sample, r.low_hz, r.high_hz)

    if key(a) != key(b) or a.stream.beam == b.stream.beam:
        raise ValueError("require distinct inputs with the same clock, polarization and RF window")
    out = dict(sweep=None, comb=None, ofdm=None)
    if any(e.status != LookupStatus.COMPLETE or e.probe_error or e.probe_result is None
           for e in (target, reference)):
        return out
    x, y = target.probe_result, reference.probe_result
    fields = {"sweep", "masked_sweep", "ofdm", "comb"}
    if not all(isinstance(h, dict) and fields.issubset(h) for h in (x, y)):
        raise ValueError("expected evidence from probe_structure")
    s, t = (z["sweep"] or z["masked_sweep"] for z in (x, y))

    def agrees(field, tolerance):
        return abs(s[field]-t[field]) <= tolerance * max(abs(s[field]), abs(t[field]))

    if s and t:
        out["sweep"] = agrees("slope_hz_s", .10) and agrees("period_s", .03)
    c, d = x["comb"], y["comb"]
    if c and d:
        df = a.stream.sample_rate_hz/(a.stop_sample-a.first_sample)
        shift = c["first_offset_hz"]-d["first_offset_hz"]
        step = (c["spacing_hz"]+d["spacing_hz"])/2
        out["comb"] = (abs(c["spacing_hz"]-d["spacing_hz"]) <= df
                       and abs(shift-round(shift/step)*step) <= 2*df)
    u, v = x["ofdm"], y["ofdm"]
    if u and v:
        out["ofdm"] = all(u[k] == v[k] for k in ("useful_samples", "prefix_samples"))
    return out
