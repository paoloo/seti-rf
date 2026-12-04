"""Reproduce the frozen fractional-drift experiment on three public ATA cutouts."""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
from time import perf_counter

import h5py
import numpy as np

from avaliar_turbo import close, hits
from inputs_turbo import convert
from obter_feixes import fetch
from seti_rf.triage import PairedFilterbanks, search_tracks
from trilhas import KINDS, LEVELS, ROW, norm

SCANS = [
    ("2025-07-03-05:10:38", "fil_60859_25484_38483581_JPLH_ATLAS_0001"),
    ("2025-07-08-04:52:40", "fil_60864_18267_64410278_JPLH_ATLAS_0001"),
    ("2025-07-09-05:20:16", "fil_60865_19957_69786865_JPLH_ATLAS_0001"),
]


def plant(power, seed):
    rng = np.random.default_rng(seed)
    scales = [norm(x)[1] for x in power]
    labels = [(level, kind) for level in LEVELS for kind in KINDS for _ in range(8)]
    truth = []
    for idx, ((level, kind), lane) in enumerate(zip(labels, rng.choice(256, len(labels), replace=False))):
        first = lane * 256 + rng.uniform(32, 223)
        slope = rng.uniform(-1., 1.)
        delta = int(rng.integers(-1, 2))
        strength = np.full(12, {"target": 0., "leak10": .1, "shared": 1., "intermittent_off": 0.}[kind])
        if kind == "intermittent_off":
            strength[rng.choice(ROW, 2, replace=False)] = 1.
        for beam, factor in enumerate((np.ones(12), strength)):
            path = first + ROW * slope + beam * delta
            left = np.floor(path).astype(int)
            frac = path - left
            for bins, weights in ((left, 1 - frac), (left + 1, frac)):
                power[beam][ROW, bins] += level * weights * factor * scales[beam][ROW, bins // 1024] / np.sqrt(12)
        truth.append((idx, kind, level, first, slope, delta))
    return truth


def associate(found, truth):
    """Match once per injection in descending search-score order."""
    labels, seen = {}, set()
    for i in sorted(range(len(found)), key=lambda i: -found[i][2]):
        for idx, kind, level, first, slope, _ in truth:
            if idx not in seen and close(found[i], (first, slope)):
                labels[i] = idx, kind, level
                seen.add(idx)
                break
    return labels


def score(paths, dat_dir, turbo, log):
    start = perf_counter()
    for p in paths:
        subprocess.run([turbo, "-M", ".13", "-m", "0", "-s", "8", "-n", "1", "-z", "n",
                        "-p", "1", "-o", str(dat_dir), str(p)], check=True, stdout=log, stderr=log,
                       env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"})
    with h5py.File(paths[0]) as a, h5py.File(paths[1]) as b:
        pair = PairedFilterbanks(a, b)
        target, reference = [hits(dat_dir / (p.stem + ".dat"), pair.grid) for p in paths]
        evidence = {(h.row, h.channel) for h in pair.candidates(on_db=3, off_db=3, tolerance_channels=1)
                    if h.coincident}
        old = []
        for hit in target:
            match = any(close(hit, ref) for ref in reference)
            n = sum((i, round(hit[0] + i * hit[1])) in evidence for i in range(12))
            old.append((*hit, match, match or n >= 2, n, ""))
        old_elapsed = perf_counter() - start
        start = perf_counter()
        new = search_tracks(a["data"][:, 0], b["data"][:, 0])
        new_elapsed = perf_counter() - start
    robust = [(h.first, h.displacement / 11, h.score, h.integrated_ratio >= .30,
               h.flagged, h.two_row_ratio, h.integrated_ratio) for h in new]
    return [("turbo", old, old_elapsed), ("tracks", robust, new_elapsed)]


def table(handle, columns):
    out = csv.writer(handle)
    out.writerow(columns.split())
    return out


def run(work, turbo):
    inputs, results = work / "inputs", work / "output"
    for path in (inputs, results, results / "entradas"):
        path.mkdir(parents=True, exist_ok=True)
    for date, stem in SCANS:
        for beam in range(2):
            path = inputs / f"{date[:10]}-b{beam}.h5"
            if not path.exists():
                fetch((date, stem, beam, inputs, 8388608))
            manifest = json.loads(path.with_suffix(".json").read_text())
            if stem not in manifest["url"] or manifest["channels"] != [8388608, 8454144]:
                raise ValueError(f"unexpected input {path}")
            shutil.copy(path.with_suffix(".json"), results / "entradas")
    with (results / "hits.csv").open("w") as h, (results / "injections.csv").open("w") as t, (
            results / "timing.csv").open("w") as timing, (work / "turbo.log").open("w") as log:
        hw = table(h, "day variant method first slope score integrated_flag flagged row_evidence integrated_ratio id kind snr")
        tw = table(t, "day id kind snr first slope offset")
        cw = table(timing, "day variant method seconds")
        for variant in ("original", "injected"):
            prepared, dat_dir = work / variant, results / ("dat-" + variant)
            dat_dir.mkdir(exist_ok=True)
            convert(inputs, prepared, blank=True)
            for index, (date, _) in enumerate(SCANS):
                day = date[:10]
                paths = [prepared / f"{day}-b{k}.h5" for k in (0, 1)]
                truth = []
                if variant == "injected":
                    with h5py.File(paths[0], "r+") as a, h5py.File(paths[1], "r+") as b:
                        power = [f["data"][:, 0].astype(float) for f in (a, b)]
                        truth = plant(power, 901731 + index)
                        for x, f in zip(power, (a, b)):
                            f["data"][:, 0] = x
                    tw.writerows((day, *r) for r in truth)
                for method, found, duration in score(paths, dat_dir, turbo, log):
                    labels = associate(found, truth)
                    for i, row in enumerate(found):
                        hw.writerow((day, variant, method, *row, *labels.get(i, (-1, "unlabeled", ""))))
                    cw.writerow((day, variant, method, duration))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("turbo", help="absolute path to turboSETI executable")
    args = p.parse_args()
    run(args.work.resolve(), args.turbo)
