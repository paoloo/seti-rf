"""Summarize each pipeline at its full queue and at equal per-scan review budgets."""
import argparse
import csv
from pathlib import Path


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def protected(row):
    return row["kind"] in ("target", "leak10")


def run(directory):
    hits, trials = (read(directory / f) for f in ("hits.csv", "injections.csv"))
    curves, summaries = [], []
    for day in sorted({r["day"] for r in trials}):
        for method in ("turbo", "tracks"):
            subset = [r for r in hits if r["method"] == method and r["day"] == day]
            planted = [r for r in trials if r["day"] == day]
            for variant in ("injected", "original"):
                h = [r for r in subset if r["variant"] == variant]
                reviewed = sorted((r for r in h if r["flagged"] == "False"),
                                  key=lambda r: (-float(r["score"]), float(r["first"])))
                p = sum(protected(r) for r in h)
                rfi = [r for r in h if r["kind"] in ("shared", "intermittent_off")]
                natural = [r for r in h if r["kind"] == "unlabeled"]
                summaries.append(dict(day=day, method=method, variant=variant, hits=len(h),
                    queue=len(reviewed), protected_detected=p, protected_kept=sum(map(protected, reviewed)),
                    protected_planted=sum(map(protected, planted)) if variant == "injected" else 0,
                    rfi_detected=len(rfi), rfi_flagged=sum(r["flagged"] == "True" for r in rfi),
                    unlabeled=len(natural), unlabeled_flagged=sum(r["flagged"] == "True" for r in natural)))
                if variant == "injected":
                    for budget in range(len(reviewed) + 1):
                        curves.append(dict(day=day, method=method, budget=budget,
                            protected_kept=sum(map(protected, reviewed[:budget]))))
    write(directory / "summary.csv", summaries)
    write(directory / "review_budgets.csv", curves)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    run(p.parse_args().directory)
