"""Blind narrowband drift search on aligned, bounded time-frequency cutouts."""
from dataclasses import dataclass
import warnings

import numpy as np
from scipy.ndimage import maximum_filter1d


@dataclass(frozen=True)
class DriftCandidate:
    """Channel coordinates refer to the first and last integrations."""

    first: int
    displacement: int
    score: float
    integrated_ratio: float
    two_row_ratio: float
    flagged: bool


def _standardize(power):
    """Standardize each row locally, merging a short trailing block."""
    output = np.full(power.shape, np.nan)
    width = power.shape[1]
    # All-masked blocks are expected in filterbanks.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "All-NaN slice encountered", RuntimeWarning)
        for start in range(0, width, 1024):
            if start and width - start < 32:
                break
            stop = min(start + 1024, width)
            if width - stop < 32:
                stop = width
            block = power[:, start:stop]
            centered = block - np.nanmedian(block, axis=1, keepdims=True)
            scale = 1.4826 * np.nanmedian(abs(centered), axis=1, keepdims=True)
            output[:, start:stop] = centered / np.where(scale > 0, scale, np.nan)
    return output


def _path_sum(beam, offsets):
    """Sum complete tracks, leaving tracks that cross a band edge undefined."""
    width = beam.shape[1]
    left, right = -min(0, min(offsets)), width - max(0, max(offsets))
    result = np.full(width, np.nan)
    if left < right:
        result[left:right] = 0
        for row, offset in zip(beam, offsets):
            result[left:right] += row[left + offset:right + offset]
    return result


def search_tracks(target, reference, *, max_displacement=None, threshold=8., contrast=.30,
                  reference_threshold=None):
    """Return ranked tracks in two simultaneous power arrays [time, channel].

    Supply aligned grids and mark unavailable samples with NaN. Search one
    integer endpoint per trial, including zero. By default the largest drift
    is one channel per integration. Scores use local median/MAD normalization.
    Flags require reference power comparable to target power in local noise
    units. The integrated reference gate defaults to the target threshold. Set
    reference_threshold explicitly to vary the target operating point alone.
    """
    on, off = (np.asarray(x, dtype=float) for x in (target, reference))
    if on.ndim != 2 or on.shape != off.shape or on.shape[0] < 2 or on.shape[1] < 32:
        raise ValueError("expected two aligned arrays with >=2 rows and >=32 channels")
    rows, width = on.shape
    distance = rows - 1 if max_displacement is None else max_displacement
    if not isinstance(distance, (int, np.integer)) or not 0 <= distance < width:
        raise ValueError("max_displacement must be an integer within the band")
    if not np.isfinite(threshold) or threshold <= 0 or not np.isfinite(contrast) or contrast <= 0:
        raise ValueError("threshold and contrast must be finite and positive")
    if reference_threshold is None:
        reference_threshold = threshold
    if not np.isfinite(reference_threshold) or reference_threshold <= 0:
        raise ValueError("reference_threshold must be finite and positive")
    on, off = (_standardize(np.where(np.isfinite(x), x, np.nan)) for x in (on, off))
    best = np.full(width, -np.inf)
    drifts = np.zeros(width, dtype=int)
    phase = np.arange(rows) / (rows - 1)
    # On an exact score tie prefer smaller absolute drift.
    for drift in sorted(range(-distance, distance + 1), key=abs):
        offsets = np.rint(phase * drift).astype(int)
        scores = _standardize(_path_sum(on, offsets)[None, :])[0]
        better = scores > best
        best[better], drifts[better] = scores[better], drift

    # One candidate per local peak. Equal-height plateaus use the first bin.
    radius = 2 * distance + 1
    peaks = np.flatnonzero((best >= threshold) & (best == maximum_filter1d(best, 2 * radius + 1)))
    candidates = []
    occupied = np.zeros(width, dtype=bool)
    for first in peaks[np.argsort(-best[peaks], kind="stable")]:
        if occupied[first]:
            continue
        occupied[max(0, first - radius):first + radius + 1] = True
        drift = drifts[first]
        path = first + np.rint(phase * drift).astype(int)
        target_power = on[np.arange(rows), path]
        average = target_power.mean()
        integrated, intermittent = -np.inf, -np.inf
        for delta in (-1, 0, 1):
            channels = path + delta
            if average <= 0 or channels.min() < 0 or channels.max() >= width:
                continue
            ref = off[np.arange(rows), channels]
            if np.all(np.isfinite(ref)) and ref.sum() / np.sqrt(rows) >= reference_threshold:
                integrated = max(integrated, ref.mean() / average)
            strong = np.isfinite(ref) & (ref >= 3.5) & (target_power > 0)
            if strong.sum() >= 2:
                ratios = ref[strong] / np.maximum(target_power[strong], average)
                intermittent = max(intermittent, np.partition(ratios, -2)[-2])
        candidates.append(DriftCandidate(int(first), int(drift), float(best[first]),
                                         float(integrated), float(intermittent),
                                         bool(max(integrated, intermittent) >= contrast)))
    return candidates
