import json

import numpy as np

from seti_rf.replay import GPS_CENTER, replay


def test_probe_errors_preserve_candidates_and_processing_order(tmp_path):
    count = 4000
    np.ones(count, dtype="<c8").tofile(tmp_path / "chunk.cf32")
    candidate = {"type": "candidate", "first_sample": 0, "stop_sample": count,
                 "low_hz": GPS_CENTER + 1_500_000, "high_hz": GPS_CENTER + 1_500_100}
    events = [{"type": "chunk", "first_sample": 0, "sample_count": count, "path": "chunk.cf32"},
              {**candidate, "id": "unknown", "probe": "future_probe"},
              {**candidate, "id": "unrelated", "probe": "gps_l1_ca"},
              {**candidate, "id": "later"}]
    stream = {"observation": "obs", "beam": "0", "tuning": "L1", "polarization": "X",
              "sample_rate_hz": 4_000_000, "center_hz": GPS_CENTER}
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"stream": stream, "capacity_samples": count, "events": events}))
    records = list(replay(path))
    assert [r["candidate"] for r in records] == events[1:]
    assert all(r["lookup"] == "complete" for r in records)
    assert all(r["probe_result"] is None for r in records)
    assert "unknown probe" in records[0]["probe_error"]
    assert "does not overlap" in records[1]["probe_error"]
    assert records[2]["probe_error"] is None
