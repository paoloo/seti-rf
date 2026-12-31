# seti-rf

One install for RF signal analysis and radio telescope RFI triage. This
experimental bundle combines the `sigint` and `sigint-rfi` projects for
evaluation at the SETI Institute.

## Install

Use Python 3.10 or newer in a fresh environment. The bundle installs the
same `sigint` and `sigint_rfi` import paths as the standalone projects,
so use a dedicated environment for the bundle.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install 'git+ssh://git@github.com/paoloo/seti-rf.git'
```

Only the bundle repository requires GitHub access. The numerical
dependencies are installed by pip. A local checkout also supports
`python -m pip install ".[dev]"`. For faster narrowband drift searches,
install `python -m pip install ".[fast]"` from the checkout. The track
search automatically uses Bottleneck for the block medians when available.
The standard installation batches the same calculations with NumPy.

## Use

```python
from seti_rf import signal, triage

with triage.SigprocFilterbank("observation.fil") as source:
    scan = triage.FilterbankScan(source)
    for hit in scan.candidates(rows=(0, 128)):
        print(hit.frequency_hz, hit.on_excess_db)
```

Use `signal.detect` for carrier and modulation analysis and
`signal.rfi` for frequency-allocation lookup and waveform probes.
Use `triage` for single-beam SIGPROC or HDF5 scans and simultaneous
paired-beam comparisons.

The bundle includes the original Python imports and the `sigint-cli`,
`sigint-gui`, and `sigint-rfi` commands. The GUI requires Tk.

```sh
sigint-rfi on.fbh5 off.fbh5 --rows 0 16 > review.jsonl
```

The triage command emits review flags and opens observations read-only.
Automatic rejection and the live CyberEther voltage bridge are planned.

## Refresh the bundle

Development happens in the upstream repositories. The bundle takes
committed copies of their source and selected self-contained tests.
[The manifest](vendor/upstream.json) records both exact source commits.

From this checkout, use sibling checkouts of both upstream repositories
or pass their paths with `--sigint` and `--sigint-rfi`:

```sh
python tools/refresh.py --sigint-ref <commit> --sigint-rfi-ref <commit>
python -m pip install -e '.[dev]'
python -m pytest
```

Review the snapshots and the upstream dependency and package-data
settings when refreshing. The bundle includes legacy code and demo
captures from the pinned sources. Confirm the applicable redistribution
terms before changing repository visibility.

## License and citation

Project code is released under the [MIT License](LICENSE). Third-party
materials remain subject to their applicable terms.

If you use this software in research, cite it using [CITATION.cff](CITATION.cff).

## Recorded voltage replay

`seti_rf.triage.VoltageHistory` retains bounded complex-voltage chunks
for one observation, beam, tuning, and polarization. Candidate lookup uses
half-open sample intervals on the same observation clock. Requests include
an RF range, which is checked against the signed tuning. A successful
lookup returns the full-band voltages over the requested time interval
and the signed baseband endpoints for the requested RF range.

Run an offline replay from any directory after installing the package:

```sh
seti-rf-replay path/to/manifest.json > evidence.jsonl
```

The manifest contains a `stream` object matching `VoltageStream`, an
integer `capacity_samples`, and an `events` array in arrival order. A
chunk event has `type: "chunk"`, `path` (little-endian CF32, relative
to the manifest), `first_sample`, `sample_count`, and optional
`file_sample` (zero-based source offset). A candidate event has
`type: "candidate"`, `id`, `first_sample`, `stop_sample`, `low_hz`,
and `high_hz`. It may override stream fields in a `stream` object
and select the `gps_l1_ca` probe with `probe`.

The output contributes one JSON record per candidate, including the
original candidate record, lookup status, and any probe result or error.

The GPS probe checks whether the requested RF interval overlaps the GPS L1
C/A main lobe. A match identifies a GPS code somewhere in the sampled
voltage cutout. A second signal can occupy the same interval. Each
candidate keeps its identifier when a probe is unknown or fails.

### Search drifting lines in a paired power cutout

`seti_rf.triage.search_tracks` searches a bounded window of simultaneous
target and reference power. This example checks the grids of paired ATA HDF5
files, reads one polarization and honors the recorded masks.

```python
import h5py
import numpy as np
from seti_rf.triage import PairedFilterbanks, search_tracks

with h5py.File("target.h5") as target, h5py.File("reference.h5") as reference:
    grid = PairedFilterbanks(target, reference).grid
    beams = []
    for f in (target, reference):
        power = f["data"][:12, 0, :65536].astype(float)
        if "mask" in f:
            power[f["mask"][:12, 0, :65536] != 0] = np.nan
        beams.append(power)
    for hit in search_tracks(*beams):
        drift_hz_s = (hit.displacement * grid.channel_step_mhz * 1e6 /
                      ((beams[0].shape[0] - 1) * grid.integration_seconds))
        print(hit.first, drift_hz_s, hit.score, hit.flagged)
```

The score measures summed target excess in local noise units. Every candidate
is returned, including those flagged for lower review priority. The two ratio
fields give the strongest qualifying integrated and two-row reference evidence
within a fixed offset of one bin. A missing qualifying measurement is recorded
as negative infinity. The default flag threshold is 0.30 in beam-normalized
power. These ratios are sensitive to relative beam response and noise.
The detector requires complete target tracks, tries one slope per integer end
displacement, and merges competing peaks within twice the maximum displacement
plus one channel at their starting frequencies. Closely spaced tracks may merge.

Set `reference_threshold=8` to keep the integrated reference gate fixed when
varying the target search threshold. To display a hit in CyberEther, pass its
cutout grid to `track_event`. For the slice starting at row and channel zero
above, keep its origin and set the grid dimensions to the array dimensions.

```python
from dataclasses import replace
from seti_rf.cyberether import track_event

cutout_grid = replace(grid, rows=beams[0].shape[0], channels=beams[0].shape[1])
events = [track_event(hit, cutout_grid) for hit in search_tracks(*beams)]
ctx.output_attrs[0]["boxes"] = waterfall.boxes(now_s, events)
```

Here `waterfall` describes the displayed pixel grid. Its frequency bounds
are channel **edges** and `flipped=True` puts the highest frequency at the
left. Use `start_s` on `track_event` when the cutout starts later on the
display timeline. Reference coincidence changes the review priority. The
waveform decoder reports source identifications separately.

### Modulation and decoded evidence for a voltage candidate

Use `"probe": "modulation_decoders"` on a candidate in a CF32 replay manifest.
Its RF limits select the samples in frequency and its midpoint supplies the
receiver tuning. Use a positive bandwidth below half the IQ sample rate.
The probe returns the spectral family, the family after checking keying, the
decoder order, and readings from Morse, differential PSK31 and (for candidate
bands wider than 4 kHz) the 1200-baud, ±2 kHz POCSAG profile. Morse and PSK31
readings carry `text_hypothesis`; `supported` means the keying is compatible.
A POCSAG `checked_address` has passed framing, BCH and parity checks.
Applications can show these fields beside the original candidate. Each replay
record retains its own identifier and RF interval.

For simultaneous candidate boxes, call `seti_rf.modulation.compare_modulation_evidence(target, reference)` on the results of `VoltageHistory.annotate(request, probe_modulation)` for the two beams. Both requests use the same observation clock, polarization, sample range and physical RF bounds. The result lists the supported text in each beam and the protocols with identical decoded content. Paging matches also require the same address. A missing beam or failed probe yields `matching_protocols=None`. A completed comparison with no agreement yields an empty list. The caller retains the individual evidence records and the candidate.

### Targeted pulsar check at two observatories

Use independent station masks when both telescopes point at the same source.
Coincidence alone cannot identify interference in this geometry. For each
station supply integrated dual-polarization power shaped (time, channel),
with missing samples represented by NaN. Use the same time origin, cadence,
frequency reference and duration for the two series.

```python
import numpy as np
from seti_rf.pulsar import screen, search, dedisperse, compare_sites

dt = 0.00262144  # seconds per integration
period, dm = 0.739681922904, 19.6191  # B1508+55
series = []
for power, mhz in [(power_ie, frequencies_ie), (power_se, frequencies_se)]:
    station = screen(power)
    data = station.cleaned
    hit = search(data, mhz, dt, period + np.arange(-120, 121, 4)*1e-6,
                 np.r_[0, np.arange(18.6, 20.71, .02)], dm)
    print(hit["period"], hit["dm"], station.rejected.mean())
    series.append(dedisperse(data, mhz, dt, dm))
print(compare_sites(*series, dt, period))
```

The screen removes anomalous channels and simultaneous broadband impulses,
clips extremes at five robust scale units and subtracts a 151-sample
moving mean. These defaults target short, dispersed pulses sampled every
few milliseconds. They can attenuate slow or low-dispersion sources.
The search ranks folded peaks by contrast against the median absolute
deviation scaled by 1.4826. This score has no calibrated false-alarm
probability. The comparison measures similarity of pulse fluctuations
against whole-rotation offsets. Correct larger station timing offsets
before comparing sites. This is an intensity analysis and preserves no
voltage phase for coherent beamforming.

### Blind phase search

For one dominant stationary transmission in a complex I/Q window, try

```python
from seti_rf.signal import search_psk

hit = search_psk(samples, sample_rate_hz)
if hit is not None:
    print(hit.order, hit.offset_hz, hit.score, hit.symbol_rate_hz)
```

No carrier, message, phase or symbol rate is required. The screen searches
for 2, 4, 8 or 16 equally spaced phase states. It selects one band by
spectral excess, rejects concentrated tones and searches powers of the
amplitude-limited complex envelope. A fallback estimates a symbol clock
and samples a filtered waveform at candidate symbol centers. The clock
estimate is present only when the fallback supplies the result.
The score is normalized spectral amplitude. The offset is signed in
sample coordinates. The search width describes the selected FFT scale.

Use at least 512 complex samples and leave space around the signal.
Results depend on S/N, window length, pulse shaping and residual drift.
An order is a symmetry hypothesis. QAM and other structured signals can
also trigger. A missing hit leaves the signal unresolved. Never use this
score alone to identify a message, veto RFI or establish a sky origin.

In a recorded replay manifest use `"probe": "blind_psk"`. The RF range
selects the search band and must span at least 512 Fourier bins. The
returned `rf_hz` accounts for the sideband convention. To inspect a
candidate for supported payloads, request `modulation_decoders`
separately. Existing replay probes and defaults are unchanged.

### Offset quadrature timing in a single beam

Use this optional probe on complex voltages from one dominant, pulse-shaped
signal. It searches for timing consistent with offset QPSK without a supplied
carrier, symbol rate or ephemeris.

```python
from seti_rf.signal import search_oqpsk

hit = search_oqpsk(samples, sample_rate_hz)
if hit is not None:
    print(hit.offset_hz, hit.symbol_rate_hz)
```

Select `"probe": "blind_oqpsk"` for replay. Replay isolates the requested RF
band first and reports the physical center in `rf_hz`. The Python API returns
the signed offset in sample coordinates. Allow at least 512 Fourier bins,
32 symbols and guard space at both band edges. Choose a band wide enough
that twice the absolute center offset plus the symbol rate stays below
half its bandwidth.

Staggering the two quadratures by half a symbol can produce lines at
`2f − R` and `2f + R` in the spectrum of the squared voltages. Their sum
gives four times the carrier offset f and their separation gives twice
the symbol rate R. The probe checks that the fourth-power peak agrees
with the sum to within one Fourier bin, rejects strong tones and checks
for aliases against the input spectrum. Both contrasts are FFT amplitude
ratios relative to the rms across bins.

The clock can disappear at low S/N or with little excess bandwidth.
A missing pair leaves the modulation unresolved. Treat a match as a
candidate for cross-beam comparison. It provides no transmitter identity,
payload or automatic interference veto.

### Mirrored sidebands in a single beam

Use complex voltages to look for a coherent relationship between two
broad modulation bands, even when the central tone is weak or absent.

```python
from seti_rf.signal import search_sidebands

hit = search_sidebands(samples, sample_rate_hz)
if hit is not None:
    print(hit.offset_hz, hit.lower_hz, hit.upper_hz, hit.contrast)
```

The defaults suit one second at 480 ksample/s. The search ranks a
seven-group moving average of median power in 1 kHz groups and selects
two 28 kHz slices. The two slice centers are reported in sampled Hz.
The peak of their complex convolution gives a sum frequency. Half that
frequency estimates the center, without using a carrier estimate. The
threshold of 7 compares peak amplitude with median amplitude over the
central half of the convolution. This ratio depends on bandwidth and
window duration. It is not a false-alarm probability.

Use `width_hz`, `bin_group_hz` and `threshold` to change the defaults.
A group must span at least four Fourier bins. Leave adequate room for
both slices and keep drift small over the selected interval. The probe
tests one pair per window. Unrelated strong bands can obscure it. A
match alone establishes neither the modulation protocol nor the origin.

Set `"probe": "mirrored_sidebands"` in a replay manifest. The requested
RF interval bounds the search. The result includes the physical center
`rf_hz`, signed sample offsets and joint phase in radians. The phase
depends on window start and receiver phase. Use separate manifests
for each beam or polarization.

### Comparing synchronized reference voltages

Use complex spectra on the same FFT grid, with matching observation times,
sampling rate, FFT length, polarization convention and spectral orientation.
The caller aligns the beams. A reference must be displaced from the target
for this use. Keep both original streams and their candidate lists.

```python
import numpy as np
from seti_rf.triage import compare_waveforms, clean_reference
from seti_rf.sidebands import select_pair

# One second of simultaneous voltages at 480 ksample/s.
x, y = [np.fft.fftshift(np.fft.fft(v)) for v in (on, off)]
pair = select_pair(x, 1.)
guards = [slice(k, k+28000) for k in (60000, 120000, 330000, 390000)]
if pair is not None:
    evidence = compare_waveforms(x, y, pair, guards)
    print(evidence.corrected, evidence.lag_samples, evidence.matched)

# Separate example, a 2 kHz band with independently measured leakage.
band = slice(239000, 241000)
result = clean_reference(x[band], y[band], nfft=len(x), leakage_bound=0.05)
if result.applied:
    derived = x.copy()
    derived[band] = result.spectrum
    cleaned_iq = np.fft.ifft(np.fft.ifftshift(derived))
```

Choose disjoint guard bands that sample the local noise without the signal.
The waveform score takes the weaker of two normalized correlations at
each lag, subtracts the guard median and maximizes over lags. The default
0.012 threshold was studied for two 28,000-bin lobes, four equal guards
and ±12 samples on this grid. Calibrate other setups explicitly. A score
is evidence for inspection, never a source label.

Only request subtraction where there is evidence of shared interference.
The leakage bound must describe the **voltage** ratio after receiver
calibration. The fit estimates reference delay and complex gain on even
bins and applies them to odd bins, then reverses their roles. Unknown
leakage, leakage above 0.10, an unusable reference or a gain times leakage
above 0.15 leaves the returned copy unchanged. These limits are conservative
operating choices. They cannot guarantee target preservation. Compare the
original and derived detections. Do not use subtraction between co-pointed
stations or two feeds of the same antenna.

### Additional signal probes

- Replay probes `sideband_survey` and `sideband_drift` search a selected RF
  interval. The first masks bins above six times median amplitude on a
  search copy and tests pairs among up to six broad peaks. The second
  searches a linear drift grid from −2 to +2 Hz/s at 0.125 Hz/s steps.
  Both require peak contrast of at least seven. Validate these settings
  against the local passband and window length.
- In `seti_rf.signal`, `survey_pairs`, `drift_peaks`, `component_peak` and
  `strongest_component` take FFT-shifted spectra and bin spacing in Hz
  (pass a slice before spacing for `component_peak`). A single lobe gives
  its own frequency. Inferring the carrier needs a second lobe or a prior.
- `phase_quality(iq, hit.order)` gives an optional QAM ambiguity flag
  for a PSK candidate, or None for insufficient signal or noise.
  It uses a noise-corrected fourth moment, tested on 16,384 samples.
  Keep flagged signals for review.
- `qo100_frames(audio)` returns CRC-valid frame starts in seconds for
  the 400 bit/s P3-D beacon profile in 8 kHz real mono audio at 1500 Hz.
  This is a known-profile check. No telemetry content is returned.

## Optional structure measurements for complex voltages

Use `"probe": "waveform_structure"` on a candidate in a CF32 replay
manifest. The result includes the original candidate, a probe result and
an `events` list for CyberEther. A measurement never changes a decision.
For an already channelized complex array use the direct API.

```python
from seti_rf.signal import measure_structure

features = measure_structure(iq, sample_rate_hz=12000)
sweep = features["sweep"] or features["masked_sweep"]
if sweep:
    print(sweep["slope_hz_s"], sweep["period_s"])
```

Use 4096 to 262144 finite complex samples. Start with a one-second
window at 12 ksample/s. The thresholds were evaluated at that scale.
Channelize wideband input first. The replay probe selects the requested
RF band without changing the sample clock. Choose a sample rate close
to the occupied bandwidth for OFDM.

* A repeating sweep produces a tone in the product of a signal and its
  delayed conjugate. The probe checks signed rates at three delays and
  searches for cycles between 10 and 200 ms with at least three periods
  in the window and at least four resolvable bins per cycle. The reported full-period span extrapolates the slope
  and can exceed the recorded band. A separate retry masks dominant
  lines on a copy. Harmonics can bias the period.
* The comb search fits a grid to at least six narrow peaks present in
  both halves and within 12 dB of the strongest component. Spacing must be at least eight FFT bins. The first offset
  is relative to the center of the selected band.
* The OFDM-like test measures local repetition of the cyclic prefix in
  alternating symbols. It searches useful lengths of 16 through 1024
  samples and guard fractions of 1/4, 1/8, 1/16 and 1/32 rounded to
  whole samples, with at least four prefix samples. It needs about 20
  symbols and skips strongly correlated or impulsive windows.

The probe reports a dominant hypothesis. Sweep harmonics can mimic a
comb. A clock match can occur for unrelated messages. Keep the original
voltages and use the waveform or message probes for additional evidence.

```python
from seti_rf.signal import probe_structure
from seti_rf.triage import compare_structure
from seti_rf.cyberether import structure_events

a = target_history.annotate(target_request, probe_structure)
b = reference_history.annotate(reference_request, probe_structure)
agreement = compare_structure(a, b)
boxes = waterfall.boxes(now_s, structure_events(a))
```

Supply synchronized requests with the same RF interval, observation,
polarization, sample rate and sample indices. For two stations, put each
station identifier in the beam field and correct clocks and frequency
grids beforehand. The comparison returns True for similar measured
parameters, False for differing parameters, and None if either input
lacks that measurement. Sweep tolerances are 10% in signed slope and
3% in period. Comb tolerances are one bin in spacing and two bins in
grid offset modulo spacing. OFDM requires both lengths to match.
CyberEther boxes cover the requested window and retain review priority.
