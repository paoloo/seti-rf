# Two-station intensity validation

These research scripts reproduce the 2025-10-03 B1508+55 experiment.
They expect the specific 12-minute recording starting at 05:48 UTC.
Provide four 8-bit CEP voltage streams (udp_*.zst) and one four-plane
rawspec filterbank (*.fil) per station in IE/ and SE/. The observations
are separate from this repository. The last port has 45 active subbands.
Frequencies use groups of 64 fine channels from the reference filterbank.
The extraction assumes 512 samples per integration and masks incomplete bins.

Run from a fresh working directory containing IE/ and SE/. Use a full Git
checkout for the historical mask. Install seti-rf in the active Python
environment and put zstd on PATH. The extractor writes about 900 MB.
Set REPO to the absolute checkout path.

```sh
mkdir analysis
cp "$REPO"/tools/lofar/*.py analysis/
git -C "$REPO" show 2a36e9c:src/seti_rf/pulsar.py > analysis/previous.py
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 analysis/extract.py
python3 analysis/check.py
python3 analysis/controls.py
python3 analysis/controls.py holdout
python3 analysis/controls.py holdout baseline
python3 analysis/regression.py
python3 analysis/waterfall.py
```

The holdout uses new injection times and strengths on the same scan.
Each site counts local and shared impulses separately. In regression.json
each row gives total, earlier detections, revised detections, losses and
gains. The offset windows include the natural sky background.
The waterfall script checks the pulse count and correlation against the
recorded two-site run before saving folded.npz. Its arrays contain folded
power, flags, relative pulse energies and whole-period correlation controls.
