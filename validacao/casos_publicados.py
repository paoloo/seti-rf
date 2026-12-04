"""Extract the public ATA beams around Figures 7 and 8 of Sheikh et al. (2026)."""
import argparse
import hashlib
import json
from pathlib import Path

import fsspec
import h5py
import numpy as np
from seti_rf.triage import PairedFilterbanks

CASES = [
    (7, "2025-07-09-05:20:16", "fil_60865_21975_69910034_JPLH_ATLAS_0001", "LoA.C1504", 1626.675919, 500),
    (8, "2025-07-05-04:50:14", "fil_60861_19928_48691345_JPLH_ATLAS_0001", "LoC.C0544", 5197.461827, 250),
]


def extract(inputs, results):
    reports = []
    for fig, date, stem, tuning, center, half_width in CASES:
        files, sources = [], []
        for beam in (0, 1):
            url = f"https://bldata.berkeley.edu/ATLAS/ATA_ATLAS/{date}/{stem}/{tuning}/{stem}-beam{beam:04}.fbh5"
            out = inputs / f"fig{fig}-beam{beam}.h5"
            with fsspec.open(url, block_size=524288) as obj, h5py.File(obj) as f, h5py.File(out, "w") as sub:
                d = f["data"]
                channel = round((center - d.attrs["fch1"]) / d.attrs["foff"])
                lo = (channel // 8192 - 1) * 8192
                assert 0 <= lo and lo + 32768 < d.shape[-1]
                item = {"url": url, "first_channel": lo, "stop_channel": lo + 32768, "rows": d.shape[0]}
                for key in ("data", "mask"):
                    v = f[key][:, :, lo:lo+32768]
                    item[key + "_sha256"] = hashlib.sha256(v.tobytes()).hexdigest()
                    ds = sub.create_dataset(key, data=v)
                    if key == "data":
                        for attr, value in d.attrs.items():
                            if attr not in ("DIMENSION_LIST", "DIMENSION_LABELS"):
                                ds.attrs[attr] = value
                        ds.attrs["nchans"] = v.shape[-1]
                        ds.attrs["fch1"] = d.attrs["fch1"] + lo * d.attrs["foff"]
                sub.attrs["CLASS"] = "FILTERBANK"
                sub.attrs["VERSION"] = "1.0"
            files.append(out)
            sources.append(item)
        with h5py.File(files[0]) as a, h5py.File(files[1]) as b:
            pair = PairedFilterbanks(a, b)
            lo = int(np.ceil((center-half_width/1e6-pair.grid.first_channel_mhz)/pair.grid.channel_step_mhz))
            hi = int(np.floor((center+half_width/1e6-pair.grid.first_channel_mhz)/pair.grid.channel_step_mhz))+1
            hs = list(pair.candidates(channels=(lo, hi), on_db=1.5, off_db=1.5, tolerance_channels=1))
            counts = []
            for db in (1.5, 2, 3, 4, 6, 12):
                on = [h for h in hs if h.on_excess_db >= db]
                both = [h for h in on if h.coincident and h.off_excess_db >= db]
                counts.append({"db": db, "on_pixels": len(on), "paired_pixels": len(both),
                               "rows_with_pairs": len({h.row for h in both})})
        reports.append({"figure": fig, "inputs": sources, "center_mhz": center,
                        "half_width_hz": half_width, "counts": counts})
    (results / "casos_publicados.json").write_text(json.dumps(reports, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("results", type=Path)
    a = p.parse_args()
    extract(a.inputs, a.results)
