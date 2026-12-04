"""Match turboSETI hits to held truth and score optional native evidence on their tracks."""
import argparse
import csv
from pathlib import Path

import h5py
import numpy as np
from seti_rf.triage import PairedFilterbanks


def hits(path, grid):
    out = []
    for line in path.read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        _, drift, snr, _, _, index, *_ = line.split()
        bins_per_row = float(drift)*grid.integration_seconds/(grid.channel_step_mhz*1e6)
        out.append((int(index), bins_per_row, float(snr)))
    return out


def close(a, b):
    return abs(a[0]-b[0]) <= 2 and abs(a[0]-b[0] + 11*(a[1]-b[1])) <= 2


def run(inputs, results, sparse=False, blank=False):
    with (results / "injecoes.csv").open() as f:
        all_truth = list(csv.DictReader(f))
    filename = "candidatos_esparsos.csv" if sparse else "candidatos_turbo.csv"
    dat_dir = results / ("turbo-esparso" if sparse else "turbo")
    if blank:
        filename = "candidatos_sem_injecao.csv"
        dat_dir = results / "turbo-original"
        all_truth = []
    with (results / filename).open("w") as f:
        out = csv.writer(f)
        out.writerow("day rep chan drift on_z off_match truth kind nominal_snr native_second_db".split())
        for path in sorted(inputs.glob("*-b0.h5")):
            stem = path.stem.removesuffix("-b0")
            day, _, rep = stem.partition("-r")
            truth = [t for t in all_truth if t["day"] == day and (not sparse or t["rep"] == rep)]
            with h5py.File(path) as a, h5py.File(inputs / (stem + "-b1.h5")) as b:
                pair = PairedFilterbanks(a, b)
                beams = [hits(dat_dir / f"{stem}-b{k}.dat", pair.grid) for k in (0, 1)]
                evidence = {(h.row, h.channel): min(h.on_excess_db, h.off_excess_db)
                            for h in pair.candidates(on_db=1.5, off_db=1.5, tolerance_channels=1)
                            if h.coincident}
            seen = set()
            for on in beams[0]:
                labels = [t for t in truth if close(on, (int(t["first"]), int(t["drift"])))]
                label = (-1, "unlabeled", "") if not labels else (labels[0]["id"], labels[0]["kind"], labels[0]["nominal_snr"])
                if labels:
                    assert len(labels) == 1 and label[0] not in seen
                    seen.add(label[0])
                rows = [evidence.get((i, round(on[0]+i*on[1])), 0.) for i in range(12)]
                out.writerow([day, rep, *on, int(any(close(on, ref) for ref in beams[1])), *label, sorted(rows)[-2]])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("results", type=Path)
    p.add_argument("--sparse", action="store_true")
    p.add_argument("--blank", action="store_true")
    a = p.parse_args()
    run(a.inputs, a.results, a.sparse, a.blank)
