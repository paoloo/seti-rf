"""Retrospective test of the packaged drift search on the original confirmation set."""
import argparse
import csv
from pathlib import Path

import h5py

from seti_rf.triage import search_tracks
from trilhas_fracionarias import associate, table


def run(work, output):
    with (work / "results/injecoes.csv").open() as f:
        ledger = list(csv.DictReader(f))
    with output.open("w") as f:
        write = table(f, "day variant first slope score integrated_flag flagged two_row_ratio integrated_ratio id kind snr")
        for variant, directory in (("original", "turbo-original"), ("injected", "turbo-inputs")):
            for path in sorted((work / directory).glob("*-b0.h5")):
                day = path.name[:10]
                truth = [(int(t["id"]), t["kind"], t["nominal_snr"], int(t["first"]), int(t["drift"]),
                          int(t["off_offset"])) for t in ledger if t["day"] == day and variant == "injected"]
                with h5py.File(path) as a, h5py.File(path.with_name(day + "-b1.h5")) as b:
                    hits = search_tracks(a["data"][:, 0], b["data"][:, 0])
                rows = [(h.first, h.displacement / 11, h.score, h.integrated_ratio >= .30, h.flagged,
                         h.two_row_ratio, h.integrated_ratio) for h in hits]
                labels = associate(rows, truth)
                for i, row in enumerate(rows):
                    write.writerow((day, variant, *row, *labels.get(i, (-1, "unlabeled", ""))))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("holdout", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    run(args.holdout, args.output)
