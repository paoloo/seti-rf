import json

import numpy as np
import pytest

from seti_rf.phase import search_psk
from seti_rf.replay import replay

FS = 16384


def make_signal(order, freq):
    rng = np.random.default_rng(500 + order)
    symbols = rng.integers(order, size=1025).repeat(16)[5:5 + FS]
    return np.exp(2j * np.pi * (symbols / order + freq * np.arange(FS) / FS + .213))


@pytest.mark.parametrize("order", [2, 4, 8, 16])
@pytest.mark.parametrize("offset", [-3388.27, 127.83, 5025.2])
def test_blind_center_and_lowest_order(order, offset):
    x = make_signal(order, offset)
    for samples in (x, .003j * x):
        hit = search_psk(samples, FS)
        assert hit.order == order
        assert abs(hit.offset_hz - offset) < .2
        assert 0 < hit.score <= 1.000001


def test_no_phase_claim_from_noise_tone_or_silence():
    rng = np.random.default_rng(67)
    noise = rng.normal(size=FS) + 1j * rng.normal(size=FS)
    tone = np.exp(2j * np.pi * 712.48 * np.arange(FS) / FS)
    for x in (noise, tone, 2 * tone + noise, np.zeros(FS, complex)):
        assert search_psk(x, FS) is None


@pytest.mark.parametrize("x,fs", [
    (np.ones(1024), FS), (np.ones(511, complex), FS),
    (np.ones((2, 512), complex), FS), (np.full(512, complex(np.nan)), FS),
    (np.ones(512, complex), 0), (np.ones(512, complex), np.inf),
])
def test_invalid_inputs(x, fs):
    with pytest.raises(ValueError):
        search_psk(x, fs)


@pytest.mark.parametrize("sideband", [1, -1])
def test_replay_selects_rf_band_before_ranking(tmp_path, sideband):
    # The stronger line is outside the selected 5 kHz passband.
    z = make_signal(4, 2500.2) + 10 * np.exp(-2j * np.pi * 3000 * np.arange(FS) / FS)
    (z if sideband == 1 else z.conj()).astype("<c8").tofile(tmp_path / "data.cf32")
    stream = dict(observation="test", beam="one", tuning="a", polarization="X",
                  sample_rate_hz=FS, center_hz=1e6, sideband=sideband)
    probe = dict(type="candidate", first_sample=0, stop_sample=FS,
                 low_hz=1e6, high_hz=1e6 + 5000, probe="blind_psk")
    events = [dict(type="chunk", first_sample=0, sample_count=FS, path="data.cf32"),
              dict(probe, id="phase"), dict(probe, id="short", high_hz=1e6 + 10),
              dict(probe, id="missing", stop_sample=FS + 1)]
    path = tmp_path / "test.json"
    path.write_text(json.dumps(dict(stream=stream, capacity_samples=FS, events=events)))
    ok, short, missing = replay(path)
    assert ok["probe_error"] is None
    assert ok["probe_result"]["order"] == 4
    assert abs(ok["probe_result"]["rf_hz"] - 1002500.2) < .2
    assert "512" in short["probe_error"]
    assert missing["lookup"] == "not_yet_available"
    assert missing["probe_result"] is None
    json.dumps([ok, short, missing], allow_nan=False)


def test_pulse_shaped_16psk_recovers_clock_without_symbol_timing():
    from seti_rf.signal import search_psk as search

    rng = np.random.default_rng(617)
    impulses = np.zeros(FS, complex)
    impulses[5::16] = np.exp(2j * np.pi * rng.integers(16, size=FS // 16) / 16)
    transition = (abs(np.fft.fftfreq(FS)) * 16 - .325) / .35
    window = np.cos(np.pi / 2 * np.clip(transition, 0, 1))
    shaped = np.fft.ifft(np.fft.fft(impulses) * window)
    x = shaped * np.exp(2j * np.pi * 1280.72 * np.arange(FS) / FS)
    hit = search(x, FS)
    assert hit.order == 16
    assert hit.symbol_rate_hz == pytest.approx(1024, abs=.5)
    assert hit.offset_hz == pytest.approx(1280.72, abs=.2)
