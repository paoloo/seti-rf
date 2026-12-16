import numpy as np
import pytest

from seti_rf.singlepulse import Pulse, cluster, match, search_block


def test_no_period_needed_and_no_tail_wrap():
    rng = np.random.default_rng(1017)
    f = np.linspace(120., 185., 64)
    dt = .003
    x = rng.normal(100., 1., (2200, 64))
    trial = 8.25
    delay = np.rint(4148.808*trial*(f**-2-f.max()**-2)/dt).astype(int)
    for k in range(4):
        x[502+k+delay, np.arange(64)] += 2.
    x[320:323] += 10.
    x[:12, 7] = np.nan
    grid = np.arange(41)/4
    hits = search_block(x, f, dt, dms=grid)
    assert len(hits)==1 and hits[0].dm==trial
    assert abs(hits[0].time-503.5*dt) <= dt
    reverse = search_block(x[:,::-1], f[::-1], dt, dms=grid)
    assert len(reverse)==1 and reverse[0].time==hits[0].time
    assert reverse[0].dm==hits[0].dm and reverse[0].width==hits[0].width
    assert reverse[0].score==pytest.approx(hits[0].score)
    assert not search_block(x, f[::-1], dt, dms=grid)
    assert not search_block(x, f, dt, dms=grid, samples=300)
    with pytest.raises(ValueError):
        search_block(x, f, dt, dms=[100])


def test_coincidence_is_one_to_one_and_dm_sensitive():
    a = Pulse(1., 6., .01, 9., 1.5)
    b = Pulse(1.003, 6.05, .01, 8., 1.504)
    c = Pulse(1.002, 19., .01, 11., 1.501)
    assert cluster([a,b,c])==[a,c]
    assert match([a,b,c],[b])==[(b,b)]
    assert match([a],[c])==[]
    assert match([a],[b],shift=.1)==[]
