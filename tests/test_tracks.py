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
