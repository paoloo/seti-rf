"""Blind search for a pair of coherently mirrored modulation sidebands."""
from dataclasses import asdict, dataclass
import numpy as np
from scipy.signal import fftconvolve, find_peaks


@dataclass(frozen=True)
class SidebandCandidate:
    """Offsets in sampled Hz, power-independent peak contrast and joint phase."""

    offset_hz: float
    lower_hz: float
    upper_hz: float
    contrast: float
    phase_rad: float


def select_pair(spectrum, bin_hz, *, width_hz=28000, bin_group_hz=1000):
    """Select two broad peaks from one or more fftshifted complex spectra.

    Returns two non-overlapping slices or None. All rows share one grid.
    """
    if not all(np.isfinite(v) and v > 0 for v in (bin_hz, width_hz, bin_group_hz)):
        raise ValueError("frequency scales must be positive and finite")
    f = np.atleast_2d(spectrum)
    if f.ndim != 2 or not np.iscomplexobj(f) or not np.isfinite(f).all():
        raise ValueError("expected finite complex spectra")
    g = round(bin_group_hz / bin_hz)
    h = round(width_hz / (2 * bin_hz))
    if g < 4 or h < 4 * g:
        raise ValueError("need four bins per group and eight groups per slice")
    groups = f.shape[1] // g
    if groups * g < 5 * h:
        raise ValueError("search band too narrow for two separated slices")
    power = abs(f[:, :groups*g]).reshape(len(f), groups, g)**2
    level = np.median(power, axis=(0, 2))
    smoothed = np.convolve(level, np.ones(7)/7, mode="same")
    indices = np.arange(groups)*g + g//2
    inside = (indices >= h) & (indices + h <= f.shape[1])
    smoothed[~inside] = -np.inf
    peaks = find_peaks(smoothed, distance=np.ceil(2.8*h/g))[0]
    peaks = peaks[inside[peaks]]
    if len(peaks) < 2:
        return None
    a, b = sorted(indices[peaks[np.argsort(smoothed[peaks])[-2:]]])
    return slice(int(a-h), int(a+h)), slice(int(b-h), int(b+h))


def measure_pair(lower, upper, low_start_hz, high_start_hz, bin_hz, *, threshold=7.0):
    """Convolve complex slices. Corresponding frequencies add to twice center.

    Start frequencies refer to the first bin of each slice. The phase of
    the product depends on the receiver and on the window time origin.
    """
    a, b = np.asarray(lower), np.asarray(upper)
    if a.ndim != 1 or a.shape != b.shape or len(a) < 32:
        raise ValueError("expected equal one-dimensional slices with at least 32 bins")
    if not all(np.isfinite(v) for v in (low_start_hz, high_start_hz, bin_hz, threshold)):
        raise ValueError("nonfinite search parameter")
    if bin_hz <= 0 or threshold <= 0 or high_start_hz-low_start_hz < len(a)*bin_hz:
        raise ValueError("need ordered disjoint slices and positive spacing and threshold")
    scaled = []
    for x in (a, b):
        if not np.iscomplexobj(x) or not np.isfinite(x).all():
            raise ValueError("expected finite complex spectra")
        peak = np.max(abs(x))
        if not peak:
            return None
        y = x / peak
        # Reject isolated tones, which also give a strong sum-frequency peak.
        if np.sum(abs(y)**2) < 16:
            return None
        scaled.append(y)
    product = fftconvolve(*scaled)
    mag = abs(product)
    i = int(mag.argmax())
    baseline = np.median(mag[len(a)//2:3*len(a)//2])
    if baseline <= 0 or mag[i] < threshold * baseline:
        return None
    center = (low_start_hz + high_start_hz + i*bin_hz)/2
    return SidebandCandidate(float(center), float(low_start_hz + len(a)*bin_hz/2),
                             float(high_start_hz + len(a)*bin_hz/2),
                             float(mag[i]/baseline), float(np.angle(product[i])))


def search_sidebands(samples, sample_rate_hz, *, width_hz=28000,
                     bin_group_hz=1000, threshold=7.0, band_hz=None):
    """Find a mirrored pair in complex voltages, optionally within signed offsets."""
    x = np.asarray(samples)
    if x.ndim != 1 or not len(x) or not np.iscomplexobj(x) or not np.isfinite(x).all():
        raise ValueError("need one finite complex voltage window")
    if not np.isfinite(sample_rate_hz) or sample_rate_hz <= 0 or not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("need a positive finite rate and threshold")
    fs = sample_rate_hz
    df = fs / len(x)
    left, right = 0, len(x)
    if band_hz is not None:
        lo, hi = band_hz
        if not -fs/2 <= lo < hi <= fs/2:
            raise ValueError("search interval must lie inside sampled bandwidth")
        left, right = np.searchsorted((np.arange(len(x))-len(x)//2)*df, [lo, hi])
    f = np.fft.fftshift(np.fft.fft(x))[left:right]
    pair = select_pair(f, df, width_hz=width_hz, bin_group_hz=bin_group_hz)
    if pair is None:
        return None
    a, b = pair
    origin = left - len(x)//2
    return measure_pair(f[a], f[b], (origin+a.start)*df, (origin+b.start)*df,
                        df, threshold=threshold)


def probe_sidebands(cutout):
    """Report the physical RF center for either sampled frequency orientation."""
    req = cutout.request
    st = req.stream
    band = sorted(st.baseband_hz(v) for v in (req.low_hz, req.high_hz))
    hit = search_sidebands(cutout.samples, st.sample_rate_hz, band_hz=band)
    if hit is not None:
        return {**asdict(hit), "rf_hz": st.rf_hz(hit.offset_hz)}
    return None
