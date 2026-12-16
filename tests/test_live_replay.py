from concurrent.futures import Future
from pathlib import Path

import numpy as np


def test_live_boxes_follow_the_power_stream_and_keep_separate_carriers(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    import cyberether_live_replay as live

    class RecordedIdentification:
        def submit(self, *args):
            result = Future()
            result.set_result({"kind": "gps_l1_ca", "source": "gps_iq", "classification": "human_made",
                               "time_s": 0, "center_hz": 1575420000})
            return result

    detector = live.Detector(RecordedIdentification())
    for start, channel in [(0, 100), (100, 799)]:
        power = np.full((live.ROWS, live.CHANNELS), 100, "<u2")
        power[20:60, channel] = 1000
        detector.feed(live.PACKET.pack(start, live.ROWS, .001, 1735.5) + power.tobytes() + bytes(live.GPS_BYTES))
    assert [e["source"] for e in detector.events] == ["gps_iq", "ata_power", "ata_power"]
    boxes = detector.boxes()
    assert [(b["x"], b["width"]) for b in boxes] == [(621., 1.), (272., 1.)]
    assert all(b["label"] == "pulsed_drifting_carrier" for b in boxes)
