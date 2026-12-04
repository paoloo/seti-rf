"""Measure fresh-process production CLI throughput, including JSONL serialization."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import h5py
from seti_rf.triage import FilterbankScan, SigprocFilterbank


def run(ata, inputs):
    with SigprocFilterbank(ata) as f:
        grid = FilterbankScan(f).grid
    with h5py.File(inputs / "2025-07-03-b0.h5") as f:
        fine = FilterbankScan(f).grid
    records = []
    for kind, files, g, db in [
        ("FRB-SIGPROC", [ata], grid, 3),
        ("ATA-HDF5-pair", [inputs/f"2025-07-03-b{i}.h5" for i in (0,1)], fine, 1.5),
    ]:
        args = [sys.executable, "-m", "sigint_rfi.cli", *map(str, files),
                "--on-db", str(db), "--off-db", str(db)]
        if len(files)==2:
            args += ["--tolerance-channels","1"]
        for repeat in range(3):
            start = perf_counter()
            result = subprocess.run(args, stdout=subprocess.PIPE, check=True)
            elapsed = perf_counter()-start
            records.append(dict(kind=kind, repetition=repeat, seconds=elapsed,
                                duration_s=g.integration_seconds*g.rows, pixels=g.rows*g.channels*len(files),
                                bytes_out=len(result.stdout), summary=json.loads(result.stdout.splitlines()[-1])))
    return records


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("fil",type=Path)
    p.add_argument("inputs",type=Path)
    a=p.parse_args()
    print(json.dumps(run(a.fil, a.inputs),indent=2))
