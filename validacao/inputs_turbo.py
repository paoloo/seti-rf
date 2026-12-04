"""Write the same seeded injections as blimpy-readable HDF5 cutouts."""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from trilhas import plant


def convert(inputs, dest, seed=20261204, blank=False):
    dest.mkdir(exist_ok=True)
    for i, fname in enumerate(sorted(inputs.glob("*-b0.h5"))):
        day = fname.name[:10]
        paths = [fname, inputs / (day + "-b1.h5")]
        power = []
        for path in paths:
            with h5py.File(path) as f:
                x = f["data"][:, 0].astype(float)
                x[(f["mask"][:, 0] != 0) | (x <= 0)] = np.nan
                power.append(x)
        if not blank:
            plant(*power, seed + i)
        for beam, path in enumerate(paths):
            meta = json.loads(path.with_suffix(".json").read_text())
            with h5py.File(path) as f, h5py.File(dest / f"{day}-b{beam}.h5", "w") as out:
                out.attrs.update(CLASS="FILTERBANK", VERSION="1.0")
                ds = out.create_dataset("data", data=power[beam][:, None].astype("f4"))
                ds.attrs.update(dict(f["data"].attrs))
                ds.attrs.update(source_name="JPLH_ATLAS", src_raj=float(meta["src_raj"]),
                                src_dej=float(meta["src_dej"]), nifs=1, nbits=32, telescope_id=9)
                out.create_dataset("mask", data=f["mask"][:])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--seed", type=int, default=20261204)
    p.add_argument("--blank", action="store_true")
    a = p.parse_args()
    convert(a.inputs, a.dest, a.seed, a.blank)
