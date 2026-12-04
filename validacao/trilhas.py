"""Blind three-slope power search and paired-beam triage on ATA archive cutouts."""
import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import h5py
import numpy as np
from scipy.ndimage import maximum_filter1d
from seti_rf.triage import PairedFilterbanks

LEVELS = (4, 8, 12, 24, 64, 160)
KINDS = ("target", "leak10", "shared", "intermittent_off")
SLOPES = (-1, 0, 1)
NROWS, NCHAN = 12, 65536
ROW = np.arange(NROWS)


def norm(x):
    """Row/block robust noise estimate on 1024-channel blocks."""
    blocks = x.reshape(-1, NCHAN // 1024, 1024)
    med = np.nanmedian(blocks, axis=-1, keepdims=True)
    sig = 1.4826 * np.nanmedian(abs(blocks - med), axis=-1, keepdims=True)
    sig[sig <= 0] = np.nan
    return ((blocks - med) / sig).reshape(x.shape), sig[:, :, 0]


def spectra(x):
    white, _ = norm(x)
    sums = []
    for drift in SLOPES:
        aligned = np.stack([np.roll(row, -i * drift) for i, row in enumerate(white)])
        summed = aligned.sum(axis=0)
        z, _ = norm(summed)
        z[:16] = z[-16:] = np.nan
        sums.append(z)
    return np.array(sums)


def search(on, off):
    a, b = spectra(on), spectra(off)
    best = np.max(np.nan_to_num(a, nan=-np.inf), axis=0)
    peaks = np.flatnonzero((best >= 8) & (best == maximum_filter1d(best, 33)))
    accepted = []
    for chan in peaks[np.argsort(-best[peaks], kind="stable")]:
        if any(abs(chan - h[0]) <= 16 for h in accepted):
            continue
        idx = int(np.nanargmax(a[:, chan]))
        ref = b[idx, chan - 1:chan + 2]
        off_z = float(np.nanmax(ref)) if np.any(np.isfinite(ref)) else float("-inf")
        accepted.append((int(chan), SLOPES[idx], float(best[chan]), off_z))
    return sorted(accepted)


def plant(on, off, seed):
    rng = np.random.default_rng(seed)
    scales = [norm(x)[1] for x in (on, off)]
    params = [(level, kind, rep) for level in LEVELS for kind in KINDS for rep in range(8)]
    lanes = rng.choice(np.arange(256), len(params), replace=False)
    truth = []
    for index, ((level, kind, rep), lane) in enumerate(zip(params, lanes)):
        first = int(lane * 256 + rng.integers(32, 224))
        slope = int(rng.choice(SLOPES))
        path = first + ROW * slope
        delta = int(rng.choice([-1, 0, 1]))
        amp = level / np.sqrt(NROWS)
        on[ROW, path] += amp * scales[0][ROW, path // 1024]
        off_path = path + delta
        factor = np.full(NROWS, {"target": 0., "leak10": .1, "shared": 1., "intermittent_off": 0.}[kind])
        if kind == "intermittent_off":
            factor[rng.choice(ROW, 2, replace=False)] = 1.
        off[ROW, off_path] += amp * scales[1][ROW, off_path // 1024] * factor
        truth.append((index, kind, level, rep, first, slope, delta))
    return truth


def matching(first, slope, hit):
    return abs(first - hit[0]) <= 2 and abs(first + 11*slope - hit[0] - 11*hit[1]) <= 2


def tables(directory):
    headers = {
        "candidatos": "day variant chan drift on_z off_z truth kind nominal_snr native_second_db",
        "injecoes": "day id kind nominal_snr rep first drift off_offset detected preexisting",
        "tempos": "day variant stage repetition seconds candidates",
    }
    handles, writers = [], {}
    for name, header in headers.items():
        handle = (directory / (name + ".csv")).open("w")
        handles.append(handle)
        writers[name] = csv.writer(handle)
        writers[name].writerow(header.split())
    return handles, writers


def run(inputs, results, seed=20261204):
    handles, out = tables(results)
    try:
        for day_index, fname in enumerate(sorted(inputs.glob("*-b0.h5"))):
            day = fname.name[:10]
            paths = [fname, inputs / (day + "-b1.h5")]
            with h5py.File(paths[0]) as a, h5py.File(paths[1]) as b:
                PairedFilterbanks(a, b)
                attrs = dict(a["data"].attrs)
                power = [f["data"][:, 0].astype(float) for f in (a, b)]
                for x, f in zip(power, (a, b)):
                    x[(f["mask"][:, 0] != 0) | (x <= 0)] = np.nan
            raw_hits = []
            for variant in ("original", "injected"):
                truth = plant(*power, seed + day_index) if variant == "injected" else []
                with TemporaryDirectory() as tmp:
                    for beam, x in enumerate(power):
                        with h5py.File(Path(tmp) / str(beam), "w") as f:
                            f.create_dataset("data", data=x[:, None].astype("f4")).attrs.update(attrs)
                    with h5py.File(Path(tmp) / "0") as a, h5py.File(Path(tmp) / "1") as b:
                        pair = PairedFilterbanks(a, b)
                        for rep in range(3):
                            start = perf_counter()
                            hits = search(a["data"][:, 0], b["data"][:, 0])
                            out["tempos"].writerow([day, variant, "drift_search", rep, perf_counter()-start, len(hits)])
                            start = perf_counter()
                            evidence = {(h.row, h.channel): min(h.on_excess_db, h.off_excess_db)
                                        for h in pair.candidates(on_db=1.5, off_db=1.5, tolerance_channels=1)
                                        if h.coincident}
                            out["tempos"].writerow([day, variant, "paired_scan", rep, perf_counter()-start, len(evidence)])
                if variant == "original":
                    raw_hits = hits
                found = set()
                for chan, slope, z, off_z in hits:
                    matching_truth = [t for t in truth if matching(t[4], t[5], (chan, slope))]
                    label = (-1, "unlabeled", "") if not matching_truth else matching_truth[0][:3]
                    if matching_truth:
                        assert label[0] not in found and len(matching_truth) == 1
                        found.add(label[0])
                    strengths = [evidence.get((i, chan + i*slope), 0.) for i in range(NROWS)]
                    out["candidatos"].writerow([day, variant, chan, slope, z, off_z, *label, sorted(strengths)[-2]])
                for idx, kind, level, rep, first, slope, delta in truth:
                    existed = any(matching(first, slope, h) for h in raw_hits)
                    out["injecoes"].writerow([day, idx, kind, level, rep, first, slope, delta, int(idx in found), int(existed)])
    finally:
        for handle in handles:
            handle.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("results", type=Path)
    p.add_argument("--seed", type=int, default=20261204)
    args = p.parse_args()
    run(args.inputs, args.results, args.seed)
