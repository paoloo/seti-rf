from dataclasses import asdict, replace
import json

import numpy as np
import pytest

from seti_rf.cyberether import ScrollingWaterfall, structure_events
from seti_rf.replay import replay
from seti_rf.signal import measure_structure, probe_structure
from seti_rf.triage import (VoltageStream, VoltageHistory, VoltageRequest, LookupStatus,
                            compare_structure)

FS = 12000
RF = 1420e6
T = np.arange(FS)/FS


def sweep(sign=1):
    u = (np.arange(FS) % 600 - 300)/FS
    return np.exp(1j*np.pi*sign*60000*u*u)


def comb(step=201.4, offset=0):
    return sum(np.exp(2j*np.pi*(k*step+offset)*T) for k in range(-5, 6))


def symbols(cp=16):
    rng = np.random.default_rng(711)
    data = np.fft.ifft(rng.choice([1, -1, 1j, -1j], size=(100, 128)), axis=1)
    return np.roll(np.c_[data[:, -cp:], data].ravel(), 53)[:FS]


def annotate(x, beam="IE613", side=1):
    stream = VoltageStream("aligned", beam, "A", "X", FS, RF, side)
    history = VoltageHistory(stream, FS)
    history.append(0, x if side == 1 else x.conj())
    req = VoltageRequest("test", stream, 0, FS, RF-5999, RF+5999)
    return history.annotate(req, probe_structure)


@pytest.mark.parametrize("x", [np.zeros(4096, complex), np.ones(12000), np.ones(512, complex),
                               np.ones((4096, 2), complex), np.full(4096, np.nan+1j)])
def test_invalid_window(x):
    with pytest.raises(ValueError):
        measure_structure(x, FS)


@pytest.mark.parametrize("sign", [-1, 1])
def test_sweep_and_unchanged_input(sign):
    data = sweep(sign)
    copy = data.copy()
    h = measure_structure(data, FS)
    assert h["sweep"]["slope_hz_s"] == pytest.approx(sign*60000, rel=.08)
    assert h["sweep"]["period_s"] == pytest.approx(.05, abs=1/FS)
    assert not h["comb"] and not h["ofdm"]
    np.testing.assert_array_equal(data, copy)
    json.dumps(h, allow_nan=False)


def test_comb_persistence_and_spacing():
    result = measure_structure(comb(), FS)
    assert result["comb"]["spacing_hz"] == pytest.approx(201.4, abs=.2)
    assert result["comb"]["teeth"] == 11
    assert not measure_structure(comb()*(T < .5), FS)["comb"]


@pytest.mark.parametrize("cp", [8, 16, 32])
def test_ofdm(cp):
    h = measure_structure(symbols(cp)*np.exp(2j*np.pi*125*T), FS)["ofdm"]
    assert (h["useful_samples"], h["prefix_samples"]) == (128, cp)
    assert h["symbol_s"] == pytest.approx((128+cp)/FS)


@pytest.mark.parametrize("x", [np.exp(2j*np.pi*1100*T), np.exp(1j*np.pi*2000*T*T),
                               np.random.default_rng(432).normal(size=(FS, 2)).view(complex).ravel()])
def test_controls(x):
    assert not any(measure_structure(x, FS).values())


@pytest.mark.parametrize("kind,source,other", [
    ("comb", comb(), comb(offset=25)), ("sweep", sweep(), sweep(-1)),
    ("ofdm", symbols(), symbols(32))])
def test_aligned_sites(kind, source, other):
    a = annotate(source)
    b = annotate(source, "SE607", -1)
    assert compare_structure(a, b)[kind] is True
    assert compare_structure(a, annotate(other, "SE607"))[kind] is False
    assert compare_structure(a, replace(b, status=LookupStatus.GAP))[kind] is None
    assert compare_structure(a, replace(b, probe_error="failed"))[kind] is None
    with pytest.raises(ValueError):
        compare_structure(a, a)
    with pytest.raises(ValueError):
        compare_structure(a, replace(b, request=replace(b.request, first_sample=1)))
    events = structure_events(a)
    assert events[0]["priority"] == "review"
    assert events[0]["classification"] == "unknown"
    boxes = ScrollingWaterfall(100, 200, .01, 1419.99, 1420.01).boxes(1, events)
    assert kind in boxes[0]["label"].lower()


def test_replay_preserves_candidates(tmp_path):
    req = annotate(comb()).request
    comb().astype("<c8").tofile(tmp_path/"comb.cf32")
    chunk = dict(type="chunk", path="comb.cf32", first_sample=0, sample_count=FS)
    candidate = dict(type="candidate", id="test", first_sample=0, stop_sample=FS,
                     low_hz=req.low_hz, high_hz=req.high_hz, probe="waveform_structure")
    path = tmp_path/"manifest.json"
    path.write_text(json.dumps(dict(stream=asdict(req.stream), capacity_samples=FS,
                                    events=[candidate, chunk, candidate])))
    missing, found = replay(path)
    assert missing["candidate"] == found["candidate"] == candidate
    assert not missing["events"]
    assert found["events"][0]["candidate_id"] == "test"
    json.dumps(found, allow_nan=False)


def test_partial_sweep_span_can_exceed_recorded_band():
    u = (np.arange(FS) % 480 - 240)/FS
    x = np.exp(1j*np.pi*500000*u*u) * (abs(u) < .006)
    hit = measure_structure(x, FS)["sweep"]
    assert hit["exceeds_band"] and hit["slope_hz_s"] == pytest.approx(500000, rel=.1)


def test_wrong_probe_and_bad_clock():
    a = annotate(comb())
    b = annotate(comb(), "SE607")
    with pytest.raises(ValueError, match="probe_structure"):
        compare_structure(a, replace(b, probe_result={"family": "noise"}))
    with pytest.raises(ValueError):
        measure_structure(comb(), -FS)


def test_noisy_sweep_with_dominant_carrier():
    rng = np.random.default_rng(417)
    noise = (rng.normal(size=FS)+1j*rng.normal(size=FS))/np.sqrt(2)
    x = .5*sweep() + 3*np.exp(2j*np.pi*237*T) + noise
    before = x.copy()
    h = measure_structure(x, FS)
    assert h["masked_sweep"] or h["sweep"]
    np.testing.assert_array_equal(x, before)


def test_independent_ofdm_payloads_can_have_matching_structure():
    # Distinct bits on a common grid should match the clock alone.
    first = annotate(symbols())
    second = annotate(np.conj(symbols()) * 1j, "SE607")
    assert compare_structure(first, second)["ofdm"] is True
    assert all(e["priority"] == "review" for e in structure_events(second))


def test_in_band_selection_does_not_relabel_an_excluded_comb():
    stream = VoltageStream("aligned", "A", "base", "X", FS, RF)
    history = VoltageHistory(stream, FS)
    history.append(0, comb(200, 3100).astype("complex128"))
    request = VoltageRequest("one", stream, 0, FS, RF-1500, RF+1500)
    ev = history.annotate(request, probe_structure)
    assert ev.probe_error or not any(ev.probe_result.values())
    assert structure_events(ev) == []


def test_keyed_carrier_is_not_a_grid_of_transmitters():
    rng = np.random.default_rng(8151)
    x = np.repeat(rng.choice([0., 1.], size=100), 480).astype(complex)
    x += .1*(rng.normal(size=len(x))+1j*rng.normal(size=len(x)))
    assert measure_structure(x, FS)["comb"] is None
