"""Evaluate GPS against published PRNs and a passive ADS-B decoder on labeled envelopes."""
import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
from seti_rf.signal import rfi

REFERENCE = {2, 11, 12, 22, 25, 31, 32}
MESSAGE = bytes.fromhex("8D4840D6202CC371C32CE0576098")


def gps(path, dest):
    raw = np.fromfile(path, dtype="<i2", count=80 * 4000 * 2)
    epochs = raw.astype("f4").view("c8").reshape(80, 4000)
    rng = np.random.default_rng(20261204)
    with (dest / "gps.csv").open("w") as f:
        out = csv.writer(f)
        out.writerow(["epoch_ms", "control", "latency_s", "prn", "reference", "ratio", "doppler_hz"])
        for epoch, clean in enumerate(epochs):
            for control, x in [("original", clean), ("shuffled", rng.permutation(clean))]:
                start = perf_counter()
                hits = {h.prn: h for h in rfi.gps.acquire(x, 4e6, doppler_span_hz=6000, threshold=1)}
                elapsed = perf_counter() - start
                for prn in range(1, 33):
                    h = hits.get(prn)
                    out.writerow([epoch, control, elapsed, prn, int(control == "original" and prn in REFERENCE),
                                  h.peak_to_secondary if h else 0, h.doppler_hz if h else ""])


def adsb(dest):
    rng = np.random.default_rng(872441)
    sps = 4
    template = np.zeros((120, sps))
    for chip in (0, 2, 7, 9):
        template.ravel()[2 * chip:2 * chip + 2] = 1
    for idx, bit in enumerate(np.unpackbits(np.frombuffer(MESSAGE, dtype="u1"))):
        start = 0 if bit else 2
        template[8 + idx, start:start + 2] = 1
    with (dest / "adsb.csv").open("w") as f:
        out = csv.writer(f)
        out.writerow(["peak_iq_snr_db", "trial", "kind", "matched", "any_message", "latency_s"])
        for db in (-3, 0, 3, 6, 9, 12, 15, 18):
            for trial in range(48):
                noise = (rng.normal(size=576) + 1j * rng.normal(size=576)) / np.sqrt(2)
                shift = rng.integers(4, 92)
                burst = np.zeros(576)
                burst[shift:shift + 480] = template.ravel() * 10**(db / 20)
                tone = np.exp(2j * np.pi * rng.uniform(-0.45, 0.45) * np.arange(576))
                for kind, signal in [("DF17", burst), ("tone", tone * 10**(db / 20)), ("noise", 0)]:
                    envelope = np.abs(noise + signal)
                    start = perf_counter()
                    messages = rfi.adsb.decode(envelope, 4e6)
                    elapsed = perf_counter() - start
                    matched = any(m.bytes_out == MESSAGE[:11] and abs(m.start_sample - shift) <= 1
                                  for m in messages)
                    out.writerow([db, trial, kind, int(matched), int(bool(messages)), elapsed])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gps_iq", type=Path)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    gps(args.gps_iq, args.results)
    adsb(args.results)
