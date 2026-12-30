import json

import numpy as np
import pytest

from seti_rf.replay import replay
from seti_rf.signal import search_oqpsk


def staggered(n, fc, sps=8, stagger=True):
    rng = np.random.default_rng(317)
    impulse = np.maximum(1-abs(np.arange(-sps, sps+1))/sps, 0)
    i, q = rng.choice([-1, 1], size=(2, n//sps+8))
    train = np.zeros(len(i)*sps, complex)
    train[::sps] = i
    train[sps//2 if stagger else 0::sps] += 1j*q
    wave = np.convolve(train, impulse, 'same')[3*sps:3*sps+n]
    return wave * np.exp(2j*np.pi*fc*np.arange(n)/n)


@pytest.mark.parametrize('n,fc,sps', [(32768, -800.2, 8), (32767, 800.2, 10),
                                      (32768, 5120, 8), (32768, 0, 16)])
def test_clock_with_unknown_rate_and_wrapped_fourth_harmonic(n, fc, sps):
    x = staggered(n, fc, sps)
    for y in [x, (1j*x*1e-8).astype('complex64')]:
        hit = search_oqpsk(y, n)
        assert abs(hit.offset_hz-fc) <= .25
        assert abs(hit.symbol_rate_hz-n/sps) <= .5


def test_no_trigger_on_noise_lines_aliases_and_synchronous_qpsk():
    n = 32768
    rng = np.random.default_rng(112)
    t = 2j*np.pi*np.arange(n)/n
    for x in [np.zeros(n, complex), np.exp(90*t), np.exp(900*t)+np.exp(-170*t),
              rng.normal(size=n)+1j*rng.normal(size=n), staggered(n, 123, stagger=False),
              staggered(n, .40*n), staggered(n, .21*n)]:
        assert search_oqpsk(x, n) is None


def test_input_validation():
    x = np.ones(1024, complex)
    for y in [x.real, x[:511], x[None], x*np.nan]:
        with pytest.raises(ValueError):
            search_oqpsk(y, 8000)
    for fs in [0, -1, np.inf, np.nan]:
        with pytest.raises(ValueError):
            search_oqpsk(x, fs)


@pytest.mark.parametrize('sign', [1, -1])
def test_replay_on_bounded_sky_band(tmp_path, sign):
    n = 65536
    x = staggered(n, 16000, 16) + 5*np.exp(-2j*np.pi*9000*np.arange(n)/n)
    (x if sign == 1 else x.conj()).astype('<c8').tofile(tmp_path/'iq')
    stream = dict(observation='scan', beam='A', tuning='a', polarization='X',
                  sample_rate_hz=n, center_hz=1e6, sideband=sign)
    events = [dict(type='chunk', first_sample=0, sample_count=n, path='iq'),
              dict(type='candidate', id='timing', first_sample=0, stop_sample=n,
                   low_hz=1004000, high_hz=1028000, probe='blind_oqpsk')]
    path = tmp_path/'manifest.json'
    path.write_text(json.dumps(dict(stream=stream, capacity_samples=n, events=events)))
    result, = replay(path)
    assert result['probe_error'] is None
    assert result['probe_result']['rf_hz'] == pytest.approx(1016000, abs=1)
    assert result['probe_result']['symbol_rate_hz'] == pytest.approx(4096, abs=1)
