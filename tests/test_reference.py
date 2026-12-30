import binascii
from types import SimpleNamespace

import numpy as np
import pytest

from seti_rf.reference import clean_reference, compare_waveforms
from seti_rf.satellite import (component_peak, drift_peaks, phase_quality, probe_drift,
                              probe_survey, qo100_frames, strongest_component, survey_pairs)
from seti_rf.voltage import VoltageStream


def noise(n=2048):
    rng = np.random.default_rng(17)
    return rng.normal(size=n) + 1j*rng.normal(size=n)


def test_delayed_reference_and_copy():
    x = noise()
    original = x.copy()
    y = x * np.exp(2j*np.pi*np.arange(len(x))*3/48000 + .6j)
    result = clean_reference(x, y, nfft=48000, leakage_bound=.1)
    assert result.applied
    assert np.max(abs(result.spectrum)) < 1e-10
    np.testing.assert_array_equal(x, original)
    assert not np.shares_memory(result.spectrum, x)


@pytest.mark.parametrize("bound,scale,reason", [(None, 1, "uncalibrated"),
    (1, 1, "excess leakage"), (.1, .1, "excess fitted gain"), (0, 0, "unusable reference")])
def test_preserve_target(bound, scale, reason):
    x = noise()
    result = clean_reference(x, x*scale, nfft=len(x), leakage_bound=bound)
    assert not result.applied and result.reason == reason
    np.testing.assert_array_equal(result.spectrum, x)
    assert not np.shares_memory(result.spectrum, x)


@pytest.mark.parametrize("bound", [-1, np.nan, np.inf])
def test_bad_bound(bound):
    with pytest.raises(ValueError):
        clean_reference(noise(), noise(), nfft=2048, leakage_bound=bound)


def test_guard_bands():
    x = noise()
    bands = [slice(0, 512), slice(512, 1024)]
    guards = [slice(1024, 1536), slice(1536, 2048)]
    with pytest.raises(ValueError):
        compare_waveforms(x, x, bands, guards)
    h = compare_waveforms(x, x, bands, guards, threshold=.5)
    assert h.raw == pytest.approx(1) and not h.matched
    y = x.copy()
    y[1024:] = np.roll(y[1024:], 32)
    y *= np.exp(2j*np.pi*3*np.arange(len(x))/len(x))
    h = compare_waveforms(x, y, bands, guards, threshold=.5)
    assert h.matched and h.lag_samples == -3
    with pytest.raises(ValueError):
        compare_waveforms(x, y, bands, bands)
    with pytest.raises(ValueError):
        compare_waveforms(x, y[:-1], bands, guards)


@pytest.mark.parametrize("side", [-1, 1])
def test_replay_survey_and_drift(side):
    n = 240000
    f = noise(n)
    i = np.arange(44000, 56000)
    f[2400+i] *= 6
    f[2400-i] += np.conj(f[2400+i])
    x = np.fft.ifft(f)
    stream = VoltageStream("obs", "beam", "tune", "X", n, 1e6, side)
    req = SimpleNamespace(stream=stream, low_hz=910000, high_hz=1090000)
    cut = SimpleNamespace(request=req, samples=x if side == 1 else x.conj())
    assert probe_survey(cut)[0]['rf_hz'] == 1002400
    assert probe_drift(cut)['rf_hz'] == pytest.approx(1002400)
    assert survey_pairs(np.fft.fftshift(f), 1)[0].offset_hz == 2400
    assert drift_peaks(np.zeros(n, complex), 1) is None


def test_lobe():
    f = noise(120000)
    k = np.arange(1, 8500)
    f[80000+k] *= 10
    f[80000-k] = f[80000+k].conj()
    freq, contrast = strongest_component(f, 1)
    assert freq == 20000 and contrast > 7
    assert component_peak(f, slice(66000, 94000), 1)[0] == freq


def test_ambiguity_and_invalid():
    assert phase_quality(np.zeros(4096, complex), 4) is None
    with pytest.raises(ValueError):
        phase_quality(noise(), 3)
    with pytest.raises(ValueError):
        survey_pairs(noise(), 1)
    with pytest.raises(ValueError):
        qo100_frames(noise())


def test_qo_crc():
    data = bytes(range(256))*2
    raw = bytes.fromhex("3915ed30") + data + binascii.crc_hqx(data, 65535).to_bytes(2, "big")
    bits = np.unpackbits(np.frombuffer(raw, dtype='u1'))
    def encode(b):
        signs = np.cumprod(1-2*np.r_[np.zeros(40), b, np.zeros(40)])
        v = np.repeat(signs, 20)*np.tile(np.r_[np.ones(10), -np.ones(10)], len(signs))
        return v*np.cos(2*np.pi*1500*np.arange(len(v))/8000)
    assert len(qo100_frames(encode(bits))) == 1
    bits[-1] ^= 1
    assert not qo100_frames(encode(bits))
