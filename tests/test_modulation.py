import json

import numpy as np
import pytest

from seti_rf.replay import replay
from sigint.ham import pocsag
from scipy.signal import hilbert


@pytest.mark.parametrize("sideband", [-1, 1])
def test_modulation_replay_keeps_checked_address_in_its_candidate_band(tmp_path, sideband):
    fs = 24000
    nco = 5500
    real = pocsag.generate(123456, "BEACON", fs, base_hz=nco)
    t = np.arange(len(real))/fs
    shift = np.exp(2j*np.pi*(-1000 - nco)*t)
    iq = hilbert(real)*shift + .25*np.exp(2j*np.pi*8000*t)
    (iq if sideband==1 else iq.conj()).astype("<c8").tofile(tmp_path/"input.cf32")
    stream = dict(observation="test",beam="on",tuning="a",polarization="X",
                  sample_rate_hz=fs,center_hz=1e6,sideband=sideband)
    events = [dict(type="chunk",first_sample=0,sample_count=len(t),path="input.cf32")]
    for name,lo,hi in [("pager",-4500,2500),("tone",7900,8100)]:
        events.append(dict(type="candidate",id=name,first_sample=0,stop_sample=len(t),
                           low_hz=1e6+lo,high_hz=1e6+hi,probe="modulation_decoders"))
    path = tmp_path/"manifest.json"
    path.write_text(json.dumps(dict(stream=stream,capacity_samples=len(t),events=events)))
    pager,tone = replay(path)
    for result in (pager,tone):
        assert result["lookup"]=="complete" and result["probe_error"] is None
    checked = pager["probe_result"]["decodes"]["pocsag1200"]
    assert (checked["address"],checked["text"],checked["supported"])==(123456,"BEACON",True)
    assert tone["candidate"]["id"]=="tone"
    assert not any(item["supported"] for item in tone["probe_result"]["decodes"].values())
