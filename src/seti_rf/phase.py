"""Blind phase-symmetry screen for one dominant signal in a complex voltage window."""
from dataclasses import asdict, dataclass
from math import isfinite

import numpy as np


@dataclass(frozen=True)
class PhaseCandidate:
    """A modulation hypothesis, not a decoded message or an origin decision."""

    order: int
    offset_hz: float
    score: float
    search_width_hz: float
    symbol_rate_hz: float | None = None


def _band(power):
    """Find the strongest contiguous excess over a robust spectral floor."""
    noise = np.median(power) / np.log(2)
    integral = np.r_[0., np.cumsum(power - noise)]
    best = None
    width = 64
    while width <= len(power):
        sums = integral[width:] - integral[:-width]
        left = int(np.argmax(sums))
        excess = sums[left] / np.sqrt(width)
        if best is None or excess > best[0]:
            best = excess, left + width // 2, width
        width *= 2
    return best, noise


def _timed(spectrum, center, width):
    """Try a second search at symbol centers when a strong clock is visible."""
    # Retain both edges of the candidate band to expose periodic overlap.
    n = len(spectrum)
    half = round(1.2 * width)
    if center < half or center + half > n or width < 128:
        return None
    bins = np.arange(-half, half)
    data = spectrum[center + bins]
    length = 8 * width
    padded = np.zeros(length, complex)
    padded[bins % length] = data
    raw = np.fft.ifft(padded)
    power = abs(raw)**2
    clock = np.fft.rfft(power, 4 * length)
    region = abs(clock[2 * width:7 * width])
    j = int(region.argmax())
    if region[j] <= 5 * np.median(region):
        return None
    idx = j + 2 * width
    cycles = idx / 4.
    # Match the central band with a root-raised-cosine taper. Estimate the
    # center from the band energy rather than the largest individual bin.
    strength = abs(data)**2
    middle = np.average(bins, weights=strength)
    relative = abs(bins - middle) / cycles
    window = np.cos(np.pi/2 * np.clip((relative - .325) / .35, 0, 1))
    padded[bins % length] *= window
    y = np.fft.ifft(padded)
    times = (np.arange(1, int(cycles)-1) - np.angle(clock[idx]) / (2*np.pi)) / cycles
    samples = np.interp(times * length, np.arange(length), y)
    amp = abs(samples)
    if not amp.any() or amp.std() > .29 * amp.mean():
        return None
    z = samples / np.maximum(amp, .5 * amp.mean())
    for order in (2, 4, 8, 16):
        z = z * z
        count = len(z)
        peaks = abs(np.fft.fft(z, 4 * count))
        i = int(peaks.argmax())
        score = peaks[i] / abs(z).sum()
        if score < max(.26, np.sqrt(26 / count)):
            continue
        # A symbol-spaced frequency is periodic modulo baud/order.
        spacing = cycles / order
        raw_offset = i * spacing / (4 * count)
        offset = raw_offset + round((middle - raw_offset) / spacing) * spacing
        return order, center + offset, float(score), cycles
    return None


def search_psk(samples, sample_rate_hz):
    """Return the lowest supported phase symmetry (2, 4, 8 or 16), or None.

    Search one complex window without a supplied carrier, baud rate, phase,
    timing or message. Assumes a stationary, isolated signal away from the
    Nyquist boundary. The score is a normalized spectral amplitude, not a
    probability. A symmetric constellation such as QAM can also trigger.
    """
    x = np.asarray(samples)
    if x.ndim != 1 or len(x) < 512 or not np.iscomplexobj(x):
        raise ValueError("need a one-dimensional window of at least 512 complex samples")
    if not isfinite(sample_rate_hz) or sample_rate_hz <= 0 or not np.isfinite(x).all():
        raise ValueError("need a positive sample rate and finite samples")
    n = len(x)
    x = x.astype(np.complex128, copy=False)
    scale = np.max(np.abs(x))
    if not np.isfinite(scale):
        raise ValueError("sample magnitude overflow")
    if not scale:
        return None
    spectrum = np.fft.fftshift(np.fft.fft(x / scale))
    power = abs(spectrum)**2
    (excess, center, width), floor = _band(power)
    if excess < 7 * floor:
        return None

    # Retain extra bins for pulse shaping. A strong isolated spectral line
    # would produce every harmonic even without any phase modulation.
    half = round(.8 * width)
    lo, hi = max(0, center - half), min(n, center + half)
    band = power[lo:hi]
    if band.max() > 0.12 * band.sum():
        return None
    k = np.arange(lo, hi) - center
    length = min(n, 4 * width)
    filtered = np.zeros(length, complex)
    filtered[k % length] = spectrum[lo:hi]
    base = np.fft.ifft(filtered)
    # Bound amplitude before exponentiation so a few outliers cannot dominate.
    rms = np.sqrt(np.mean(abs(base)**2))
    z = base / np.maximum(abs(base), rms)
    for order in (2, 4, 8, 16):
        z = z * z
        a = abs(z)
        norm = a.sum()
        if not norm:
            return None
        peak = abs(np.fft.fft(z, 2 * length))
        idx = int(peak.argmax())
        score = float(peak[idx] / norm)
        # Allow for short windows and the number of independent spectral bins.
        effective = min(width, norm**2 / np.dot(a, a))
        if score < max(.16, np.sqrt(22 / effective)):
            continue
        signed = idx if idx < length else idx - 2 * length
        offset = (center - n // 2 + signed / (2 * order)) * (sample_rate_hz / n)
        if -sample_rate_hz / 2 <= offset < sample_rate_hz / 2:
            return PhaseCandidate(order, float(offset), score, float(width * sample_rate_hz / n))
    timed = _timed(spectrum, center, width)
    if timed is not None:
        order, bin_index, score, cycles = timed
        offset = (bin_index - n // 2) * (sample_rate_hz / n)
        return PhaseCandidate(order, float(offset), score, float(width * sample_rate_hz / n),
                              float(cycles * sample_rate_hz / n))
    return None


def probe_psk(cutout):
    """Search a replay window, respecting physical RF limits and sideband."""
    return _probe_phase(cutout, search_psk)


def probe_oqpsk(cutout):
    """Search only the requested RF interval for offset-quadrature timing."""
    from .oqpsk import search_oqpsk
    return _probe_phase(cutout, search_oqpsk)


def _probe_phase(cutout, search):
    request = cutout.request
    stream = request.stream
    fs = stream.sample_rate_hz
    samples = cutout.samples
    n = len(samples)
    if n < 512:
        raise ValueError("need at least 512 complex samples")
    low, high = sorted(stream.baseband_hz(f) for f in (request.low_hz, request.high_hz))
    if low < -fs / 2 or high > fs / 2 or high <= low:
        raise ValueError("requested band must be inside the sampled RF range")
    # Extract the requested RF interval before ranking signals.
    start, stop = np.searchsorted(np.fft.fftshift(np.fft.fftfreq(n, 1/fs)), [low, high])
    if start == 0 and stop == n:
        hit = search(samples, fs)
        center = 0.
    else:
        if stop - start < 512:
            raise ValueError("requested band must span at least 512 Fourier bins")
        bins = np.fft.fftshift(np.fft.fft(samples))[start:stop]
        center = (start + len(bins)//2 - n//2) * fs / n
        hit = search(np.fft.ifft(np.fft.ifftshift(bins)), fs * len(bins) / n)
    if hit is None:
        return None
    offset = center + hit.offset_hz
    rf = stream.rf_hz(offset)
    if not request.low_hz <= rf <= request.high_hz:
        return None
    return {**asdict(hit), "offset_hz": offset, "rf_hz": rf}
