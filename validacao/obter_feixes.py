"""Retrieve only the ATA HDF5 hyperslabs used in the pilot via HTTP Range."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import fsspec
import h5py
import numpy as np

OBS = [
    ("2025-07-03-05:10:38", "fil_60859_24992_38453552_JPLH_ATLAS_0001"),
    ("2025-07-08-04:52:40", "fil_60864_17864_64385681_JPLH_ATLAS_0001"),
    ("2025-07-09-05:20:16", "fil_60865_19553_69762207_JPLH_ATLAS_0001"),
]
HOLDOUT = [
    ("2025-07-05-04:50:14", "fil_60861_17506_48543518_JPLH_ATLAS_0001"),
    ("2025-07-10-05:16:28", "fil_60866_19225_75015625_JPLH_ATLAS_0001"),
]
ROWS, CHANNELS = 12, 65536


def fetch(job):
    day, stem, beam, directory, start = job
    url = (f"https://bldata.berkeley.edu/ATLAS/ATA_ATLAS/{day}/{stem}/LoA.C0928/"
           f"{stem}-beam{beam:04}.fbh5")
    path = directory / f"{day[:10]}-b{beam}.h5"
    with fsspec.open(url, block_size=524288) as stream, h5py.File(stream, "r") as src:
        with h5py.File(path.with_suffix(".part"), "w") as out:
            meta = {"url": url, "shape_original": list(src["data"].shape),
                    "rows": [0, ROWS], "channels": [start, start + CHANNELS]}
            for name in ("data", "mask"):
                values = src[name][:ROWS, :, start:start + CHANNELS]
                if values.shape != (ROWS, 1, CHANNELS):
                    raise ValueError(f"incomplete region in {url}")
                ds = out.create_dataset(name, data=values)
                meta[name + "_sha256"] = hashlib.sha256(values.tobytes()).hexdigest()
                if name == "data":
                    for key in ("tstart", "tsamp", "fch1", "foff"):
                        ds.attrs[key] = src[name].attrs[key]
                        meta[key] = float(ds.attrs[key])
                    ds.attrs["fch1"] += start * ds.attrs["foff"]
                    meta["fch1"] = float(ds.attrs["fch1"])
                    ds.attrs["nchans"] = CHANNELS
                    for key in ("source_name", "src_raj", "src_dej"):
                        meta[key] = str(src[name].attrs.get(key))
            out.attrs["source_url"] = url
    path.with_suffix(".part").replace(path)
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--holdout", action="store_true")
    args = parser.parse_args()
    directory = args.directory
    directory.mkdir(exist_ok=True, parents=True)
    scans = HOLDOUT if args.holdout else OBS
    start = 16_777_216 if args.holdout else 0
    jobs = [(day, stem, beam, directory, start) for day, stem in scans for beam in (0, 1)]
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(fetch, jobs))
