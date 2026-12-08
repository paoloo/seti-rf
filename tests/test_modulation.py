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


def test_paired_content_uses_supported_fields_and_preserves_missing_reference():
    from dataclasses import replace
    from seti_rf.modulation import compare_modulation_evidence
    from seti_rf.voltage import LookupStatus, VoltageEvidence, VoltageRequest, VoltageStream

    stream = VoltageStream("scan","target","baseband","X",24000,1e6)
    req = VoltageRequest("c",stream,0,24000,997000,1003000)
    fields = {"supported": True, "address": 8, "text": "BEACON"}
    on = VoltageEvidence(req,LookupStatus.COMPLETE,{"decodes":{"pocsag1200":fields}})
    ref_req = replace(req,stream=replace(stream,beam="reference"))
    off = replace(on,request=ref_req)
    assert compare_modulation_evidence(on,off)["matching_protocols"] == ["pocsag1200"]
    for changes in ({"address":9},{"supported":False},{"text":"OTHER"}):
        other = replace(off,probe_result={"decodes":{"pocsag1200":{**fields,**changes}}})
        assert compare_modulation_evidence(on,other)["matching_protocols"] == []
    missing = VoltageEvidence(ref_req,LookupStatus.GAP)
    assert compare_modulation_evidence(on,missing)["matching_protocols"] is None
    for invalid in (on,replace(off,request=replace(ref_req,first_sample=1))):
        with pytest.raises(ValueError,match="distinct beams"):
            compare_modulation_evidence(on,invalid)
