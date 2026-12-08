import numpy as np
import pytest

from seti_rf.triage import search_tracks


@pytest.mark.parametrize("drift", [-7, 7])
def test_drift_and_reference_contrast(drift):
    rng = np.random.default_rng(812)
    on, off = rng.normal(size=(2, 12, 1051))
    rows = np.arange(12)
    path = 1032 + np.rint(rows / 11 * drift).astype(int)
    on[rows, path] += 45
    off[rows, path + 1] += 4.5
    hit, = search_tracks(on, off)
    assert (hit.first, hit.displacement) == (1032, drift)
    assert hit.integrated_ratio < .30 and not hit.flagged
    off[[1, 8], path[[1, 8]] + 1] += 40
    hit, = search_tracks(on, off)
    assert hit.two_row_ratio > .30 and hit.flagged


def test_masked_reference_and_band_edge():
    rng = np.random.default_rng(812)
    on = rng.normal(size=(8, 256))
    off = np.full_like(on, np.nan)
    on[np.arange(8), np.arange(8)] += 60
    hit, = search_tracks(on, off)
    assert (hit.first, hit.displacement, hit.flagged) == (0, 7, False)
    # A row with no usable noise estimate invalidates every target track.
    on[0] = 0
    assert search_tracks(on, off) == []


def test_edges_do_not_wrap():
    from seti_rf.tracks import _path_sum

    arr = np.ones((3, 10))
    sums = _path_sum(arr, np.array([0, -1, -2]))
    np.testing.assert_array_equal(sums[2:], 3)
    assert np.isnan(sums[:2]).all()


def test_rejects_incompatible_cutouts():
    with pytest.raises(ValueError, match="aligned"):
        search_tracks(np.ones((3, 128)), np.ones((4, 128)))


def test_reference_gate_can_stay_fixed_when_target_threshold_changes():
    rng = np.random.default_rng(812)
    on, off = rng.normal(size=(2, 12, 256))
    on[:, 80] += 45
    off[:, 80] += 7
    hit, = search_tracks(on, off, threshold=50)
    fixed, = search_tracks(on, off, threshold=50, reference_threshold=8)
    assert hit.first == fixed.first == 80 and hit.score == fixed.score
    assert hit.integrated_ratio == -np.inf and fixed.integrated_ratio > 0
    with pytest.raises(ValueError, match="reference_threshold"):
        search_tracks(on, off, reference_threshold=np.nan)


@pytest.mark.parametrize("width", [32, 1024, 1055, 1056, 2048, 2051])
def test_batched_normalization_matches_block_definition(width):
    import warnings
    from seti_rf.tracks import _standardize

    # Strided, read-only input with missing, tied, zero-scale and all-missing blocks.
    rng = np.random.default_rng(918)
    data = rng.integers(-5, 8, size=(5, 2 * width)).astype(float)[:, ::2]
    data[1, ::3] = np.nan
    data[2, :1024] = np.nan
    data[3] = 7.
    data.flags.writeable = False
    expected = np.full(data.shape, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        start = 0
        while start < width:
            stop = min(start + 1024, width)
            if width - stop < 32:
                stop = width
            block = data[:, start:stop]
            centered = block - np.nanmedian(block, axis=1, keepdims=True)
            scale = 1.4826 * np.nanmedian(abs(centered), axis=1, keepdims=True)
            expected[:, start:stop] = centered / np.where(scale > 0, scale, np.nan)
            start = stop
    np.testing.assert_array_equal(_standardize(data), expected)


def test_batched_reference_contrast_matches_individual_paths():
    from seti_rf.tracks import _reference_contrasts

    rng = np.random.default_rng(55)
    rows, width = 17, 48
    phase = np.arange(rows) / (rows - 1)
    on = rng.uniform(1, 7, size=(rows, width))
    off = rng.uniform(0, 9, size=(rows, width))
    off[2, 0:20] = np.nan
    starts = np.array([0, 4, 24, 47])
    drifts = np.array([0, -4, 5, -2])
    off[:, 23:32] = 0
    expected = []
    for start, drift in zip(starts, drifts):
        path = start + np.rint(phase * drift).astype(int)
        target = on[np.arange(rows), path]
        integrated, brief = -np.inf, -np.inf
        for offset in (-1, 0, 1):
            channels = path + offset
            if min(channels) < 0 or max(channels) >= width:
                continue
            ref = off[np.arange(rows), channels]
            if np.isfinite(ref).all() and ref.sum() / np.sqrt(rows) >= 8:
                integrated = max(integrated, ref.mean() / target.mean())
            strong = np.isfinite(ref) & (ref >= 3.5) & (target > 0)
            if sum(strong) >= 2:
                ratios = ref[strong] / np.maximum(target[strong], target.mean())
                brief = max(brief, sorted(ratios)[-2])
        expected.append((integrated, brief))
    measured = _reference_contrasts(on, off, starts, drifts, phase, 8)
    np.testing.assert_array_equal(np.column_stack(measured), expected)
