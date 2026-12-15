import numpy as np
import pytest
from seti_rf.pulsar import compare_sites, dedisperse, delays, fold, screen, search


def test_dedispersion_order_and_edges():
    f = np.array([100, 200])
    shifts = delays(f, .001, 1)
    assert shifts.tolist() == [311, 0]
    x = np.zeros((500, 2))
    x[shifts + 5, [0, 1]] = 1
    x[0, 0] = 10
    for a, b in [(x, f), (x[:, ::-1], f[::-1])]:
        y = dedisperse(a, b, .001, 1)
        assert len(y) == 189 and y[5] == y.sum() == 2
    with pytest.raises(ValueError):
        dedisperse(x, f, .001, 10)


def test_independent_masks_protect_periodic_source():
    rng = np.random.default_rng(1508)
    f = np.linspace(110, 190, 48)
    shifts = delays(f, .002, 2)
    times = np.arange(40, 19000, 250)
    amps = rng.uniform(1, 4, len(times))
    streams = []
    for channel in (1, 27):
        x = rng.normal(100, 1, (20000, len(f)))
        x[times[:, None] + shifts, np.arange(len(f))] += amps[:, None]
        x[:, channel] += 500
        x[4000] += 30
        x[5000:5020, 7] = np.nan
        st = screen(x)
        assert st.channels.sum() == 1 and st.channels[channel]
        assert st.impulses[4000] and st.rejected[5000, 7]
        data = st.cleaned
        assert np.isfinite(data).all() and not data[4000].any()
        hit = search(data, f, .002, [.49, .5, .51], [0, 2, 4], 2)
        assert hit["period"] == .5 and hit["dm"] == 2
        streams.append(dedisperse(data, f, .002, 2))
    comparison = compare_sites(*streams, .002, .5)
    assert comparison["aligned"] > comparison["max_slide"]


def test_control_and_bad_input():
    assert fold(np.zeros(1024), .001, .256)[1] == 0
    with pytest.raises(ValueError):
        screen(np.ones((128, 8)))
    with pytest.raises(ValueError):
        delays([0, 100], .01, 1)
    with pytest.raises(ValueError):
        compare_sites(np.ones(1024), np.ones(1024), .001, .256)


def test_weak_common_excess_and_steady_carrier():
    rng = np.random.default_rng(613)
    x = rng.normal(100, 1, (4096, 128))
    x[:, 15] += 155  # below the threefold power cut
    x[106] += 1.8
    x[301, :8] += 20
    st = screen(x)
    assert np.flatnonzero(st.channels).tolist() == [15]
    assert np.flatnonzero(st.impulses).tolist() == [106]
    assert not st.rejected[301, :8].any()
