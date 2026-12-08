"""Blind narrowband drift search on aligned, bounded time-frequency cutouts."""
from dataclasses import dataclass
import warnings

import numpy as np
from scipy.ndimage import maximum_filter1d

try:
    from bottleneck import nanmedian as _fast_nanmedian
except ImportError:
    _fast_nanmedian = None


@dataclass(frozen=True)
class DriftCandidate:
    """Channel coordinates refer to the first and last integrations."""

    first: int
    displacement: int
    score: float
    integrated_ratio: float
    two_row_ratio: float
    flagged: bool


def _block_medians(blocks):
    """Use the dense median kernel for complete blocks, ignoring NaNs elsewhere."""
    if _fast_nanmedian is not None:
        return _fast_nanmedian(blocks, axis=1)
    missing = np.isnan(blocks).any(axis=1)
    if not missing.any():
        return np.median(blocks, axis=1)
    medians = np.empty(len(blocks))
    if not missing.all():
        medians[~missing] = np.median(blocks[~missing], axis=1, overwrite_input=True)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "All-NaN slice encountered", RuntimeWarning)
        medians[missing] = np.nanmedian(blocks[missing], axis=1, overwrite_input=True)
    return medians


def _normalize_blocks(blocks):
    """Normalize writable row blocks in place with bounded scratch space."""
    batch = max(1, 65536 // blocks.shape[1])
    for start in range(0, len(blocks), batch):
        values = blocks[start:start + batch]
        values -= _block_medians(values)[:, None]
        scales = 1.4826 * _block_medians(abs(values))
        values /= np.where(scales > 0, scales, np.nan)[:, None]


def _standardize(power):
    """Standardize each row locally, merging a short trailing block."""
    output = np.array(power, dtype=float, copy=True, order="C")
    width = output.shape[1]
    full, tail = divmod(width, 1024)
    if not tail:
        _normalize_blocks(output.reshape(-1, 1024))
    else:
        if full and tail < 32:
            full -= 1
        end = full * 1024
        for row in output:
            if end:
                _normalize_blocks(row[:end].reshape(-1, 1024))
            _normalize_blocks(row[None, end:])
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


def _reference_contrasts(on, off, starts, displacements, phase, threshold):
    """Evaluate the three fixed reference offsets for a batch of candidate tracks."""
    rows, width = on.shape
    times = np.arange(rows)
    path = starts[:, None] + np.rint(displacements[:, None] * phase).astype(int)
    target = on[times, path]
    average = target.mean(axis=1)
    integrated = np.full(len(starts), -np.inf)
    intermittent = np.full(len(starts), -np.inf)
    for delta in (-1, 0, 1):
        channels = path + delta
        inside = (channels.min(axis=1) >= 0) & (channels.max(axis=1) < width) & (average > 0)
        ref = off[times, channels.clip(0, width - 1)]
        persistent = inside & np.isfinite(ref).all(axis=1) & (ref.sum(axis=1) / np.sqrt(rows) >= threshold)
        integrated[persistent] = np.fmax(integrated[persistent],
                                         ref.mean(axis=1)[persistent] / average[persistent])
        strong = inside[:, None] & (ref >= 3.5) & np.isfinite(ref) & (target > 0)
        ratios = np.full(ref.shape, -np.inf)
        np.divide(ref, np.maximum(target, average[:, None]), out=ratios, where=strong)
        ratios.partition(rows - 2, axis=1)
        np.fmax(intermittent, ratios[:, -2], out=intermittent)
    return integrated, intermittent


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
        np.copyto(best, scores, where=better)
        drifts[better] = drift

    # One candidate per local peak. Equal-height plateaus use the first bin.
    radius = 2 * distance + 1
    peaks = np.flatnonzero((best >= threshold) & (best == maximum_filter1d(best, 2 * radius + 1)))
    selected = []
    occupied = np.zeros(width, dtype=bool)
    for first in peaks[np.argsort(-best[peaks], kind="stable")]:
        if not occupied[first]:
            selected.append(first)
            occupied[max(0, first - radius):first + radius + 1] = True

    candidates = []
    # Limit the temporary candidate-by-integration arrays on long observations.
    batch_size = max(1, 65536 // rows)
    for start in range(0, len(selected), batch_size):
        bins = np.asarray(selected[start:start + batch_size])
        integrated, intermittent = _reference_contrasts(on, off, bins, drifts[bins], phase,
                                                        reference_threshold)
        for first, total, brief in zip(bins, integrated, intermittent):
            candidates.append(DriftCandidate(int(first), int(drifts[first]), float(best[first]),
                                             float(total), float(brief), bool(max(total, brief) >= contrast)))
    return candidates
