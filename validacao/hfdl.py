"""Replay the bundled off-air HFDL fixture and sample-permutation control."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from seti_rf.signal import hfdl

path = Path(hfdl.__file__).with_name("fixtures") / "hfdl_1200bps.cf32"
with TemporaryDirectory() as d:
    control = Path(d) / "control.cf32"
    rng = np.random.default_rng(3261)
    rng.permutation(np.fromfile(path, "<c8")).tofile(control)
    report = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "sample_rate_hz": 8000}
    for label, f in [("original", path), ("shuffled", control)]:
        start = perf_counter()
        frames = hfdl.decode_file(str(f), 8000)
        report[label] = {"seconds": perf_counter()-start,
                         "frames": [{"mode": h.mode, "label": h.label, "crc_ok": h.crc_ok} for h in frames]}
print(json.dumps(report, indent=2))
