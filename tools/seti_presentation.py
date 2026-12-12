"""Generate a timed, single-file CyberEther presentation from the original ATA demo."""
import argparse
import inspect
import json
from pathlib import Path
import struct
from textwrap import indent

import numpy as np
from sigint.ham import morse
from seti_rf.signal import rfi
from seti_rf.cyberether import ScrollingWaterfall
from cyberether_live_replay import PACKET, PACKET_BYTES, CHANNELS, ROWS, graph, sweep_regions

# One 100-ms power block and a simultaneous 1-ms snapshot of the GPS receiver.
IQ_COUNT = 4000
SIZE = ROWS * CHANNELS * 2 + IQ_COUNT * 4
HEIGHT = 540
WIDTH = CHANNELS // 2
SWEEP_SEGMENTS = 16
RF = 1735.5 - .5 * np.arange(CHANNELS)
TRIALS = (120, 220, 320, 420, 520)


def background(source):
    # The earlier demo contains a burst at 7 s and a strong carrier near the end.
    values = []
    with source.open("rb") as f:
        for i in range(49):
            data = f.read(PACKET_BYTES)
            if PACKET.unpack_from(data) != (i * ROWS, ROWS, .001024, 1735.5):
                raise ValueError("expected original ATA replay packets")
            values.append(np.frombuffer(data, "<u2", ROWS * CHANNELS, PACKET.size))
    original = np.concatenate(values).reshape(-1, CHANNELS)
    # Nearest native integration on the 1 ms presentation clock.
    return original[np.rint((np.arange(20000) % 5000) / 1.024).astype(int)]


def generate(source, destination):
    power = background(source)
    rng = np.random.default_rng(122026)
    iq = (rng.normal(size=(200, IQ_COUNT)) + 1j*rng.normal(size=(200, IQ_COUNT))) * 150
    t = np.arange(IQ_COUNT) / 4e6
    chips = rfi.gps.generate_ca_code(11)[np.floor(t * 1.023e6).astype(int)]
    iq[30:44] += 125 * chips * np.exp(2j*np.pi*2500*t)
    # Display the code spectrum with a visibility boost on the coarse ATA grid.
    lobe = np.sinc((RF-1575.42)/1.023)**2
    power[3000:4400] += np.rint(400*lobe).astype("u2")
    audio = morse.generate("CQ QO100", 8000, wpm=32, tone_hz=1000)
    envelope = np.pad(audio**2, (0, -len(audio) % 8)).reshape(-1, 8).mean(axis=1)
    power[4700:4700+len(envelope), 951] += np.rint(900*envelope).astype("u2")
    for arrival, dm in [(10500, 220), (17500, 420)]:
        delay = np.rint(4148808*dm*(RF**-2 - RF[0]**-2)).astype(int)
        for k, level in enumerate((70, 130, 110, 65)):
            power[arrival+delay+k, np.arange(CHANNELS)] += level
    for start in range(13000, 15000, 200):
        power[start:start+35, 450:610] += rng.integers(160, 350, (35, 160), dtype="u2")
    with destination.open("wb") as f:
        for block, snapshot in zip(power.reshape(200, ROWS, CHANNELS), iq):
            f.write(block.astype("<u2").tobytes())
            f.write(np.rint(snapshot.view(float)).astype("<i2").tobytes())


class Live:
    def __init__(self):
        self.power = np.empty((20000, CHANNELS), dtype="u2")
        self.image = np.zeros((HEIGHT, WIDTH), dtype="f4")
        self.screen = ScrollingWaterfall(HEIGHT, WIDTH, .01, 1063.75, 1735.75)
        self.events = []
        self.n = 0
        self.gps = None
        self.cw = None
        self.pulses = []
        self.last_burst = -2000
        self.delays = {dm: np.rint(4148808*dm*(RF**-2 - RF[0]**-2)).astype(int)
                       for dm in TRIALS}
        self.lag = max(d.max() for d in self.delays.values()) + 4
        self.previous = 0

    def add(self, name, source, start, regions, human=True):
        event = dict(kind=name, source=source, time_s=start/1000, detected_s=self.n/1000,
                     classification="human_made" if human else "unknown", regions=regions)
        self.events.append(event)
        return event

    def radio(self, block, iq, start):
        # Acquire a spreading code independently of the displayed power enhancement.
        gps_bin = np.argmin(abs(RF-1575.42))
        elevated = np.median(block[:, gps_bin]) > 2*self.floor[gps_bin]
        if elevated and (self.gps is None or start > self.gps["regions"][0][1]*1000+1):
            hits = rfi.gps.acquire(iq, 4000000, doppler_span_hz=6000)
            if hits:
                hit = max(hits, key=lambda h: h.peak_to_secondary)
                self.gps = self.add(f"GPS L1 PRN {hit.prn}", "I/Q code", start,
                                    [[start/1000, self.n/1000, 1574.397, 1576.443]])
                self.gps["doppler_hz"] = float(hit.doppler_hz)
        elif elevated:
            self.gps["regions"][0][1] = self.n/1000
        ratios = block/self.floor
        wide = (ratios > 1.9).sum(axis=1) > 100
        marks = (ratios > 3) & ~wide[:, None]
        if elevated and self.gps:
            marks[:, abs(RF-1575.42) < 1.023] = False
        for channel in np.flatnonzero(marks.sum(axis=0) >= 8):
            rows = np.flatnonzero(marks[:, channel])
            first = start+int(rows[0])
            if self.cw is None:
                f = float(RF[channel])
                event = self.add("Keyed carrier", "Power", first,
                                 [[first/1000, self.n/1000, f-.25, f+.25]], False)
                self.cw = (event, channel)
            if channel == self.cw[1]:
                self.cw[0]["regions"][0][1] = (start+int(rows[-1])+1)/1000
        if self.cw:
            event, channel = self.cw
            region = event["regions"][0]
            if self.n - region[1]*1000 > 350:
                level = self.power[round(region[0]*1000):self.n, channel].astype(float)
                gate = np.repeat(level > 3*self.floor[channel], 8)
                message = morse.decode(gate*np.sin(np.arange(len(gate))*np.pi/4), 8000)
                if message and message.text and not message.unrecognized:
                    event.update(kind="Morse "+message.text, classification="human_made",
                                 decoded_s=self.n/1000)
                self.cw = None
        for row in np.flatnonzero(wide):
            stamp = start+int(row)
            if not self.pulses or stamp-self.pulses[-1] > 100:
                self.pulses.append(stamp)
            if len(self.pulses) >= 3:
                gaps = np.diff(self.pulses[-3:])
                if np.ptp(gaps) <= 3:
                    bins = np.flatnonzero(ratios[row] > 1.9)
                    if len(self.pulses) == 3 and stamp == self.pulses[-1]:
                        self.rfi = self.add(f"Periodic RFI {1000/gaps.mean():.1f} Hz", "Power",
                                            self.pulses[0], [[self.pulses[0]/1000, self.n/1000,
                                            float(RF[bins[-1]])-.25, float(RF[bins[0]])+.25]])
                    if hasattr(self, "rfi"):
                        self.rfi["regions"][0][1] = (stamp+1)/1000

    def pulses_dm(self):
        stop = self.n-self.lag
        if stop <= self.previous:
            return
        best = None
        channels = np.arange(CHANNELS)
        for dm, delay in self.delays.items():
            times = np.arange(self.previous, stop+3)[:, None]+delay
            values = self.power[times, channels]/self.floor-1
            profile = np.clip(values, -.5, 1).mean(axis=1)
            scores = np.convolve(profile, np.ones(4)/4, mode="valid")
            peak = int(scores.argmax())
            candidate = (float(scores[peak]), self.previous+peak, dm)
            if best is None or candidate > best:
                best = candidate
        self.previous = stop
        score, arrival, dm = best
        if score > .32 and arrival-self.last_burst > 500:
            self.last_burst = arrival
            regions = sweep_regions(arrival/1000, RF, self.delays[dm]/1000, .004)
            event = self.add(f"FRB candidate DM {dm}", "Dispersion", arrival, regions, False)
            event.update(dm_pc_cm3=dm, excess=score)

    def feed(self, data):
        block = np.frombuffer(data, "<u2", ROWS*CHANNELS).reshape(ROWS, CHANNELS)
        iq = np.frombuffer(data, "<i2", IQ_COUNT*2, ROWS*CHANNELS*2).astype("f4").view("c8")
        start = self.n
        self.n += ROWS
        self.power[start:self.n] = block
        if not start:
            self.floor = np.maximum(np.median(block, axis=0), 1)
        self.radio(block, iq, start)
        self.pulses_dm()
        visible = (block/self.floor).reshape(10, 10, WIDTH, 2).max(axis=(1, 3))
        self.image[:-10] = self.image[10:]
        self.image[-10:] = np.clip((visible[:, ::-1]-.99)*1.1, 0, 1)
        v = self.image
        rgb = np.stack((np.clip(1.9*v-.39, 0, 1), np.clip(1.8*v-.72, 0, 1),
                        np.clip(2*v, 0, .9)), axis=-1)
        boxes = self.screen.boxes(self.n/1000, self.events)
        for box in boxes:
            # Make subpixel events legible without moving the center of the detection.
            for coord, extent, limit, minimum in (("x","width",WIDTH,8), ("y","height",HEIGHT,5)):
                size = max(minimum, box[extent])
                box[coord] = min(limit-size, max(0, box[coord]-(size-box[extent])/2))
                box[extent] = size
        return rgb, boxes


def compute(ctx):
    global live, due, started
    now = time.monotonic()
    if now < due:
        return YIELD(due-now)
    if live is None or live.n == 20000:
        live = Live()
        started = now
    rgb, boxes = live.feed(memoryview(ctx.inputs[0]).cast("B"))
    ctx.outputs[0][...] = rgb
    ctx.output_attrs[0]["boxes"] = boxes
    report = dict(time_s=live.n/1000, count=len(live.events), events=live.events)
    ctx.env["live"] = report
    due = started+live.n/1000
    with path.open("w" if live.n == ROWS else "a") as f:
        print(json.dumps(dict(**report, boxes=boxes, elapsed=time.monotonic()-started),
                         default=float, allow_nan=False), file=f)
    if live.n == 20000:
        path.replace(path.with_name("completed.jsonl"))


def workflow(data, result):
    prelude = f"""import time, json
from pathlib import Path
import numpy as np
from seti_rf.cyberether import ScrollingWaterfall
from seti_rf.signal import rfi
from sigint.ham import morse
path = Path({str(result.resolve())!r})
live = None
due = 0
ROWS, CHANNELS, HEIGHT, WIDTH = {ROWS}, {CHANNELS}, {HEIGHT}, {WIDTH}
TRIALS, SWEEP_SEGMENTS, IQ_COUNT = {TRIALS}, {SWEEP_SEGMENTS}, {IQ_COUNT}
RF = 1735.5 - .5*np.arange(CHANNELS)
"""
    code = "\n\n".join([prelude, inspect.getsource(sweep_regions), inspect.getsource(Live),
                         inspect.getsource(compute)])
    layout = graph(data, result)
    layout = layout[:layout.index("      code: |-")] + "      code: |-\n" + indent(code, " "*8) + "\n" + layout[layout.index("      inputCount:"):]
    return (layout.replace("ATA and GPS | real-time replay", "SETI-RF | ATA injection replay")
            .replace(f"batchSize: {PACKET_BYTES//8}", f"batchSize: {SIZE//8}")
            .replace("[200, 672, 3]", f"[{HEIGHT}, {WIDTH}, 3]")
            .replace("## Real-time detection", "## SETI-RF | Live triage of simulated signals")
            .replace("ATA waterfall", "ATA background + injections")
            .replace("attachedHeight: 350", "attachedHeight: 440")
            .replace("height: 230", "height: 320"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--source", type=Path, help="Generate data from the original live.cf32")
    args = parser.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    data = args.folder/"seti20.cf32"
    if args.source:
        generate(args.source, data)
    if data.stat().st_size != 200*SIZE:
        raise ValueError("expected exactly 200 presentation packets")
    (args.folder/"seti20.yaml").write_text(workflow(data, args.folder/"live.jsonl"))
