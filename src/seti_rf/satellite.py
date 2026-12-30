"""Optional satellite and modulation diagnostics. Frequencies are baseband Hz."""
from dataclasses import dataclass
from itertools import combinations
import binascii

import numpy as np
from scipy.fft import fft, ifft
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks, hilbert

from .sidebands import measure_pair, select_pair


def _complex(x):
    x = np.asarray(x)
    if x.ndim != 1 or len(x) < 32 or not np.iscomplexobj(x) or not np.isfinite(x).all():
        raise ValueError("expected a finite complex vector of at least 32 samples")
    return x


def _spacing(df):
    if not np.isfinite(df) or df <= 0:
        raise ValueError("need positive finite Fourier spacing")


def component_peak(spectrum, band, bin_hz):
    """Measure one lobe by self-convolution. Returns (lobe Hz, contrast).

    The output is a lobe frequency, not a unique carrier. Input is fftshifted.
    """
    _spacing(bin_hz)
    f = _complex(spectrum)
    if not isinstance(band, slice) or band.step not in (None, 1):
        raise ValueError("expected a contiguous slice")
    start, stop, _ = band.indices(len(f))
    v = _complex(f[start:stop])
    mag = abs(ifft(fft(v, 2*len(v))**2))
    k = int(mag.argmax())
    floor = np.median(mag[len(v)//2:3*len(v)//2])
    return (start-len(f)//2+k/2)*bin_hz, float(mag[k]/floor) if floor > 0 else 0.


def _levels(f, df):
    _spacing(df)
    group = round(1000/df)
    half = round(14000/df)
    if group < 4 or len(f) < 4*half:
        raise ValueError("need finer resolution or a wider search interval")
    blocks = len(f)//group
    power = (abs(f[:blocks*group])**2).reshape(blocks, group)
    return np.convolve(np.median(power, axis=1), np.ones(7)/7, mode="same"), group, half


def strongest_component(spectrum, bin_hz):
    """Find the strongest broad lobe in an fftshifted complex spectrum."""
    f = _complex(spectrum)
    level, g, h = _levels(f, bin_hz)
    edge = int(np.ceil(h/g))
    center = (level[edge:-edge].argmax()+edge)*g + g//2
    return component_peak(f, slice(center-h, center+h), bin_hz)


def survey_pairs(spectrum, bin_hz, *, blank_lines=True):
    """Search up to six broad peaks in an fftshifted spectrum, in pairs."""
    f = _complex(spectrum)
    if blank_lines:
        mag = abs(f)
        f = np.where(mag > 6*np.median(mag), 0, f)
    level, g, h = _levels(f, bin_hz)
    peaks = find_peaks(level, distance=32)[0]
    centers = peaks[np.argsort(level[peaks])[::-1]]*g + g//2
    centers = centers[(centers >= h) & (centers+h <= len(f))][:6]
    hits = []
    for i, j in combinations(sorted(centers), 2):
        if j-i < 2*h:
            continue
        hit = measure_pair(f[i-h:i+h], f[j-h:j+h], (i-h-len(f)//2)*bin_hz,
                           (j-h-len(f)//2)*bin_hz, bin_hz)
        if hit:
            hits.append(hit)
    return sorted(hits, key=lambda hit: -hit.contrast)


@dataclass(frozen=True)
class DriftPeak:
    contrast: float
    offset_hz: float
    drift_hz_s: float


def drift_peaks(spectrum, bin_hz, rates=None):
    """Return stationary and best mid-window peaks from one selected pair.

    Input is fftshifted. Both scores are diagnostics, including subthreshold
    peaks. The default grid spans +/-2 Hz/s in steps of 0.125 Hz/s.
    """
    f = _complex(spectrum)
    _spacing(bin_hz)
    pair = select_pair(f, bin_hz)
    if pair is None:
        return None
    a, b = pair
    n = 2*(a.stop-a.start)
    time = (np.arange(n)/n-.5)/bin_hz
    product = ifft(f[a], n)*ifft(f[b], n)
    grid = np.arange(-16, 17)/8 if rates is None else tuple(rates)
    peaks = []
    for rate in dict.fromkeys([0., *grid]):
        if not np.isfinite(rate):
            raise ValueError("nonfinite drift rate")
        power = abs(fft(product*np.exp(-2j*np.pi*rate*time**2)))
        i = int(power.argmax())
        baseline = np.median(power[n//4:3*n//4])
        if baseline <= 0:
            return None
        offset = (i+a.start+b.start-2*(len(f)//2))*bin_hz/2
        peaks.append(DriftPeak(float(power[i]/baseline), float(offset), float(rate)))
    return peaks[0], max(peaks, key=lambda p: p.contrast)


@dataclass(frozen=True)
class PhaseQuality:
    sn_ratio: float
    fourth_moment: float
    ambiguous: bool


def phase_quality(samples, order):
    """Flag possible QAM in a PSK candidate. Tested on 16,384-sample windows."""
    x = _complex(samples)
    if order not in (2, 4, 8, 16) or len(x) < 1024:
        raise ValueError("need PSK order and at least 1024 samples")
    power = abs(fft(x))**2/len(x)
    groups = power[:len(x)//256*256].reshape(-1, 256)
    floor = np.quantile(groups.mean(1), .25)/.957
    p = abs(x)**2
    signal = p.mean()-floor
    if floor <= 0 or signal <= 0:
        return None
    fourth = 2+(np.mean(p*p)-2*p.mean()**2)/signal**2
    return PhaseQuality(float(signal/floor), float(fourth),
                        bool(order > 2 and signal/floor >= .85 and fourth > 1.235))


def qo100_frames(audio, sample_rate_hz=8000):
    """CRC-valid P3-D frame times (s) in 8 kHz mono QO-100 audio centered at 1500 Hz."""
    x = np.asarray(audio)
    if (sample_rate_hz != 8000 or x.ndim != 1 or np.iscomplexobj(x)
            or not np.isfinite(x).all()):
        raise ValueError("expected finite 8 kHz real mono audio")
    if len(x) < 4144*20:
        return []
    v = hilbert(x.astype(float))*np.exp(-2j*np.pi*1500*np.arange(len(x))/8000)
    phase = np.unwrap(np.angle(uniform_filter1d(v*v, 320)))/2
    s = np.cumsum(np.r_[0, (v*np.exp(-1j*phase)).real])
    soft = 2*s[10:-10]-s[:-20]-s[20:]
    timing = int(np.argmax([np.mean(abs(soft[i::20])) for i in range(20)]))
    signs = soft[timing::20] > 0
    bits = np.logical_xor(signs[:-1], signs[1:]).astype('i4')
    sync = np.unpackbits(np.frombuffer(bytes.fromhex('3915ed30'), dtype='u1')).astype('i4')
    starts = np.flatnonzero(np.correlate(2*bits-1, 2*sync-1, 'valid') == 32)
    return [float((timing+20*(i+1))/8000) for i in starts
            if i+4144 <= len(bits)
            and binascii.crc_hqx(np.packbits(bits[i+32:i+4144]).tobytes(), 65535) == 0]


def _cutout(cutout):
    req = cutout.request
    x = _complex(cutout.samples)
    fs = req.stream.sample_rate_hz
    lo, hi = sorted(req.stream.baseband_hz(v) for v in (req.low_hz, req.high_hz))
    if not -fs/2 <= lo < hi <= fs/2:
        raise ValueError("requested interval outside sampled band")
    df = fs/len(x)
    i, j = np.searchsorted((np.arange(len(x))-len(x)//2)*df, [lo, hi])
    center = (i+(j-i)//2-len(x)//2)*df
    return np.fft.fftshift(fft(x))[i:j], df, center


def probe_drift(cutout):
    """Replay a bounded window. Report physical RF and signed sky-frequency drift."""
    f, df, center = _cutout(cutout)
    peaks = drift_peaks(f, df)
    if peaks is None or peaks[1].contrast < 7:
        return None
    fixed, best = peaks
    stream = cutout.request.stream
    return dict(rf_hz=stream.rf_hz(center+best.offset_hz),
                drift_hz_s=stream.sideband*best.drift_hz_s,
                contrast=best.contrast, stationary_contrast=fixed.contrast)


def probe_survey(cutout):
    """Replay a bounded window and retain each distinct pair hypothesis."""
    f, df, center = _cutout(cutout)
    stream = cutout.request.stream
    return [dict(rf_hz=stream.rf_hz(center+h.offset_hz), contrast=h.contrast,
                 slice_centers_hz=sorted(stream.rf_hz(center+v)
                                         for v in (h.lower_hz, h.upper_hz)))
            for h in survey_pairs(f, df)]
