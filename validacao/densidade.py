"""Run turboSETI on original slices and on eight disjoint sets of 24 injections per scan."""
import argparse
import csv
from pathlib import Path
from time import perf_counter

import h5py
from turbo_seti import FindDoppler


def run(raw, dense, results, scratch):
    with (results / "injecoes.csv").open() as f:
        truth = list(csv.DictReader(f))
    scratch.mkdir(exist_ok=True)
    dest = results / "turbo-esparso"
    dest.mkdir(exist_ok=True)
    with (results / "tempos_turbo.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["day", "rep", "beam", "seconds"])
        for path in sorted(dense.glob("*.h5")):
            day, beam = path.stem.split("-b")
            with h5py.File(path) as planted, h5py.File(raw / path.name) as clean:
                for rep in range(-1, 8):
                    x = clean["data"][:]
                    for row in truth:
                        if row["day"] == day and int(row["rep"]) == rep:
                            start = int(row["first"])//256*256
                            x[:,:,start:start+256] = planted["data"][:,:,start:start+256]
                    subset = scratch / f"{day}-r{rep}-b{beam}.h5"
                    with h5py.File(subset, "w") as out:
                        out.attrs.update(dict(planted.attrs))
                        ds = out.create_dataset("data", data=x)
                        ds.attrs.update(dict(planted["data"].attrs))
                        out.create_dataset("mask", data=clean["mask"][:])
                    start = perf_counter()
                    fd = FindDoppler(str(subset), max_drift=0.13, min_drift=0., snr=8.,
                                     out_dir=str(dest), n_coarse_chan=1, blank_dc=False)
                    fd.search()
                    w.writerow([day, rep, beam, perf_counter()-start])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "dense", "results", "scratch"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    run(a.raw, a.dense, a.results, a.scratch)
