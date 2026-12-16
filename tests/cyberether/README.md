# CyberEther real-time replay

The Python block imports the installed `seti-rf` package and processes
the replay as it arrives. CyberEther shows a scrolling ATA waterfall and
a detection table. The demo reports GPS L1 C/A from recorded IQ, a
dispersed ATA pulse at the supplied DM of 219.81 pc cm⁻³, and a synthetic
pulsed drifting carrier. Only detections in the ATA power stream receive waterfall boxes. GPS code identifications appear in the table with source `gps_iq`. For ATA events, the Python block sets the output tensor's `boxes` attribute
with `seti_rf.cyberether.ScrollingWaterfall`, and the Frame block draws
the boxes as the waterfall scrolls. The dispersed pulse is traced by one
box per sub-band along its sweep. Boxes need a CyberEther build whose
Frame block supports the `boxes` attribute. Playback loops about every 14 seconds, including
a four-second hold at the end.

## Recorded demo

[![CyberEther replay showing the ATA waterfall and detection table](./demo.gif)](./output-small.mp4)

The animation and MP4 show the earlier replay display. The current graph includes a source column and boxes only the ATA detections.

## Run on macOS

From the `seti-rf` repository root, activate the `core` Conda environment
and install the package:

```sh
conda activate core
python -m pip install .
```

Place the local replay recording at `tests/cyberether/live.cf32`. Generate
the workflow with paths for your checkout, then start CyberEther with
the same Python runtime:

```sh
python tools/cyberether_live_replay.py graph \
  tests/cyberether/live.cf32 \
  tests/cyberether/inline.json \
  tests/cyberether/live.yaml

/Applications/CyberEther.app/Contents/MacOS/cyberether \
  --python-runtime "$CONDA_PREFIX/lib/libpython3.12.dylib" \
  tests/cyberether/live.yaml
```

Playback starts when CyberEther opens the workflow. The detection table
updates during playback. Regenerate the workflow after moving the checkout
because the data and report paths are absolute.

## Files

| File | Purpose |
| --- | --- |
| [`live.yaml`](./live.yaml) | CyberEther flowgraph with the inline Python detector, waterfall, and detection table. |
| `live.cf32` | Local 40 MiB replay fixture carrying ATA filterbank power and GPS IQ in fixed packets. CyberEther uses CF32 as the transport for those packets. Ordinary raw CF32 IQ uses a different layout. |
| `inline.json` | Generated snapshot of the current cycle's detections. Each detection updates the snapshot, and the next cycle replaces it when its first detection arrives. |
| [`output-small.mp4`](./output-small.mp4) | Screen recording of the demo. |
| [`demo.gif`](./demo.gif) | Animated preview of the recording, 10 fps at 960 px, for inline display on GitHub. |

Git ignores the local replay fixture and generated JSON report.

## SETI presentation replay

With this checkout installed, generate the 20-second data file and graph from the original demo recording.

```sh
python tools/seti_presentation.py presentation --source tests/cyberether/live.cf32
```

For an existing seti20.cf32, regenerate paths with `python tools/seti_presentation.py presentation`. Open presentation/seti20.yaml with the same CyberEther Python runtime as above. The graph writes completed.jsonl after each full loop. The packet layout differs from live.cf32. Each 100 ms packet holds 100 × 1344 little-endian unsigned 16-bit powers and 4000 signed 16-bit complex GPS samples. The first five seconds of the recorded ATA background repeat. The graph identifies a simulated GPS code, Morse text and periodic interference and highlights two injected dispersed pulses. The GPS display is a boosted spectral illustration. The Morse signal uses the text CQ QO100 at a demonstration frequency in the ATA band.
