"""Measure the effect of treating a GPS-positive cutout as a veto on a separate tone."""
import argparse
import csv
from time import perf_counter

import numpy as np
from seti_rf.signal import rfi


def run(path, output):
    iq = np.fromfile(path, "<i2", count=80 * 8000).astype("f4").view("c8").reshape(80, 4000)
    rng = np.random.default_rng(62307)
    with open(output, "w") as f:
        out = csv.writer(f)
        out.writerow(["epoch", "fft_bin", "original_peak", "injected_peak", "any_gps", "seconds", "before_local", "after_local"])
        for epoch, x in enumerate(iq):
            k = int(rng.integers(100, 900))
            # Exactly one frequency bin; within the main lobe of GPS L1 C/A.
            amp = np.sqrt(np.mean(abs(x)**2) * 10**(-15/10))
            y = x + amp*np.exp(2j*np.pi*k*np.arange(len(x))/len(x) + 1j*rng.uniform(0, 2*np.pi))
            before = int(np.argmax(abs(np.fft.fft(x))))
            after = int(np.argmax(abs(np.fft.fft(y))))
            start = perf_counter()
            hits = rfi.gps.acquire(y, 4e6, doppler_span_hz=6000)
            elapsed = perf_counter() - start
            local = []
            for v in (x, y):
                power = abs(np.fft.fft(v))**2
                peaks = (power > 16*np.median(power)) & (power > np.roll(power, 1)) & (power > np.roll(power, -1))
                local.append(int(peaks[k]))
            out.writerow([epoch, k, before, after, int(bool(hits)), elapsed, *local])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("iq")
    p.add_argument("csv")
    a = p.parse_args()
    run(a.iq, a.csv)
