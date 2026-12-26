import numpy as np
import pytest
from types import SimpleNamespace

from seti_rf.sidebands import measure_pair, probe_sidebands, search_sidebands
from seti_rf.voltage import VoltageStream

FS = 240000


def pair(carrier=0, mirrored=True):
    rng = np.random.default_rng(231)
    f = rng.normal(size=FS) + 1j*rng.normal(size=FS)
    # Conjugate mirror about +2400 Hz, with a phase offset.
    i = np.arange(44000, 56000)
    f[2400+i] *= 4
    f[2400-i] += np.exp(.8j)*(f[2400+i].conj() if mirrored else 4*rng.normal(size=len(i)))
    f[2400] = carrier
    return np.fft.ifft(f)


@pytest.mark.parametrize("carrier", [0, 10000])
def test_no_carrier_required(carrier):
    result = search_sidebands(pair(carrier), FS)
    assert result.offset_hz == 2400
    assert result.lower_hz < 0 < result.upper_hz
    assert result.phase_rad == pytest.approx(.8, abs=.04)


@pytest.mark.parametrize("sideband", [1, -1])
def test_physical_frequency(sideband):
    stream = VoltageStream("obs", "beam", "tune", "X", FS, 1e6, sideband)
    req = SimpleNamespace(stream=stream, low_hz=910000, high_hz=1090000)
    x = pair()
    hit = probe_sidebands(SimpleNamespace(request=req, samples=x if sideband == 1 else x.conj()))
    assert hit["rf_hz"] == 1002400


def test_unrelated_and_tones():
    assert search_sidebands(pair(mirrored=False), FS) is None
    assert search_sidebands(np.zeros(FS, complex), FS) is None
    tone = np.zeros(500, complex)
    tone[201] = 1
    assert measure_pair(tone, tone, 0, 1000, 1) is None


@pytest.mark.parametrize("kw", [dict(width_hz=3), dict(bin_group_hz=0),
                                 dict(band_hz=(-1, 1)), dict(threshold=np.nan),
                                 dict(band_hz=(0, FS))])
def test_invalid_scales(kw):
    with pytest.raises(ValueError):
        search_sidebands(pair(), FS, **kw)


def test_manifest(tmp_path):
    import json
    from seti_rf.replay import replay

    pair().astype("<c8").tofile(tmp_path / "in.cf32")
    stream = dict(observation="obs", beam="beam", tuning="tune", polarization="X",
                  sample_rate_hz=FS, center_hz=1e6)
    event = dict(type="candidate", first_sample=0, stop_sample=FS, low_hz=881000,
                 high_hz=1119000, probe="mirrored_sidebands")
    data = dict(stream=stream, capacity_samples=FS, events=[
        dict(type="chunk", path="in.cf32", first_sample=0, sample_count=FS),
        dict(event, id="ok"), dict(event, id="narrow", low_hz=1118000)])
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(data))
    hit, narrow = replay(path)
    assert hit["probe_result"]["rf_hz"] == 1002400
    assert "too narrow" in narrow["probe_error"]


def test_phase_scramble_preserves_spectrum_but_breaks_mirror():
    x = pair()
    rng = np.random.default_rng(100)
    f = np.fft.fft(x)
    scrambled = np.fft.ifft(f * np.exp(2j*np.pi*rng.random(FS)))
    assert search_sidebands(scrambled, FS) is None
    original = search_sidebands(x, FS)
    turned = search_sidebands(x * 1j, FS)
    assert original.offset_hz == turned.offset_hz
    assert abs(turned.phase_rad - original.phase_rad) == pytest.approx(np.pi)
