"""Opt-in comparisons and reference cancellation on aligned complex FFT bins."""
from dataclasses import dataclass
from operator import index

import numpy as np


def _inputs(target, reference, delay):
    x, y = np.asarray(target), np.asarray(reference)
    if x.ndim != 1 or x.shape != y.shape or len(x) < 32:
        raise ValueError("need matching one-dimensional spectra with at least 32 bins")
    if not all(np.iscomplexobj(z) and np.isfinite(z).all() for z in (x, y)):
        raise ValueError("need finite complex spectra")
    if not 0 <= index(delay) < len(x) // 2:
        raise ValueError("invalid delay search")
    return x, y, np.arange(-delay, delay+1)


@dataclass(frozen=True)
class WaveformMatch:
    raw: float
    corrected: float
    lag_samples: int
    matched: bool


def compare_waveforms(target, reference, bands, guards, *, max_delay=12, threshold=None):
    """Compare two sidebands at a common lag against disjoint guard slices.

    Inputs are synchronized, fftshifted complex spectra on the same grid.
    The threshold is empirical for 28,000 bins per slice and four guards.
    A match is evidence for review, not an instruction to reject.
    """
    x, y, delays = _inputs(target, reference, max_delay)
    bands, guards = tuple(bands), tuple(guards)
    if len(bands) != 2 or len(guards) < 2:
        raise ValueError("need two bands, at least two guards and a positive threshold")
    intervals = []
    for s in bands + guards:
        if not isinstance(s, slice) or s.step not in (None, 1):
            raise ValueError("use contiguous slices")
        start, stop, _ = s.indices(len(x))
        if stop-start < 32 or s.start != start or s.stop != stop:
            raise ValueError("use explicit in-range bounds and at least 32 bins")
        intervals.append((start, stop))
    ordered = sorted(intervals)
    if (len({b-a for a, b in intervals}) != 1 or
            any(a[1] > b[0] for a, b in zip(ordered, ordered[1:]))):
        raise ValueError("all slices must be disjoint and equally wide")
    width = bands[0].stop - bands[0].start
    if threshold is None:
        if (len(x), width, len(guards), max_delay) != (480000, 28000, 4, 12):
            raise ValueError("supply a calibrated threshold for this geometry")
        threshold = .012
    if not 0 < threshold <= 1:
        raise ValueError("threshold must be in (0, 1]")
    basis = np.exp(2j*np.pi*np.outer(delays, np.arange(width))/len(x))

    def correlation(s):
        a, b = x[s], y[s]
        scale = np.linalg.norm(a)*np.linalg.norm(b)
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("unmeasurable signal or guard band")
        return abs(basis @ (a.conj()*b))/scale

    common = np.minimum(*map(correlation, bands))
    excess = common - np.median([correlation(g) for g in guards], axis=0)
    i = int(excess.argmax())
    return WaveformMatch(float(common.max()), float(excess[i]), int(delays[i]),
                         bool(excess[i] > threshold))


@dataclass(frozen=True)
class CleaningResult:
    spectrum: np.ndarray
    applied: bool
    reason: str
    max_gain: float


def _fit(x, y, nfft, delays):
    # Fit even bins to predict odd bins and vice versa. A common start
    # frequency changes only the fitted complex phase at each delay.
    bins = np.arange(len(x))
    phase = np.exp(2j*np.pi*np.outer(delays, bins/nfft))
    models = phase*y
    weights = np.empty_like(x, dtype=np.complex128)
    for split in (0, 1):
        train = bins[split::2]
        test = bins[1-split::2]
        power = np.vdot(y[train], y[train]).real
        if not np.isfinite(power) or power <= 0:
            return None
        cross = models[:, train].conj() @ x[train]
        k = abs(cross).argmax()
        weights[test] = cross[k]/power * phase[k, test]
    return weights


def clean_reference(target, reference, *, nfft, leakage_bound=None, max_delay=4):
    """Return a separate complex spectral slice for a displaced reference.

    nfft is the original FFT length. Supply an independently calibrated
    upper bound on the target voltage ratio (reference / target). Unknown
    leakage, a bound above 0.1 or predicted fixed-gain loss above 15%
    leaves the returned copy unchanged. Do not use on co-pointed feeds.
    The check cannot account for all bias in estimating adaptive weights.
    """
    x, y, delays = _inputs(target, reference, max_delay)
    if index(nfft) < len(x):
        raise ValueError("nfft must span the slice")
    if leakage_bound is None:
        return CleaningResult(x.copy(), False, "uncalibrated", 0.)
    if not np.isfinite(leakage_bound) or leakage_bound < 0:
        raise ValueError("need a nonnegative finite voltage bound")
    if leakage_bound > .1:
        return CleaningResult(x.copy(), False, "excess leakage", 0.)
    weights = _fit(x, y, nfft, delays)
    if weights is None or not np.isfinite(weights).all():
        return CleaningResult(x.copy(), False, "unusable reference", 0.)
    gain = float(np.max(abs(weights)))
    if gain*leakage_bound > .15:
        return CleaningResult(x.copy(), False, "excess fitted gain", gain)
    return CleaningResult(x - weights*y, True, "derived spectrum", gain)
