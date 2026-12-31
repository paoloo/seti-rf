"""Helpers for CyberEther flowgraphs.

The CyberEther Frame block draws the boxes listed in its input tensor's
``boxes`` attribute. :class:`ScrollingWaterfall` turns detection regions in
seconds and MHz into those boxes for a waterfall whose newest row is at the
bottom, so a Python block can highlight each detection where it appears::

    waterfall = ScrollingWaterfall(rows=200, columns=672, row_s=0.01024,
                                   low_mhz=1063.75, high_mhz=1735.75)
    ctx.output_attrs[0]["boxes"] = waterfall.boxes(now_s, events)

An event marks its location with ``regions``, a list of
``[start_s, stop_s, low_mhz, high_mhz]`` rectangles. Events without regions
are skipped.
"""
from dataclasses import dataclass

__all__ = ["CLASSIFICATION_COLORS", "DEFAULT_COLOR", "ScrollingWaterfall", "track_event", "structure_events"]

CLASSIFICATION_COLORS = {
    "human_made": [1.0, 0.62, 0.1, 1.0],
    "unknown": [0.2, 1.0, 0.75, 1.0],
}
DEFAULT_COLOR = [1.0, 0.85, 0.2, 1.0]


def track_event(hit, grid, *, start_s=0.0):
    """Locate a search_tracks result on its input grid, in seconds and MHz.

    start_s is the start of the cutout on the displayed timeline. Adjacent
    integrations at the same fitted channel share one Frame rectangle.
    """
    if grid.rows < 2 or grid.channel_step_mhz == 0 or grid.integration_seconds <= 0:
        raise ValueError("expected a drift search grid with time and frequency spacing")
    if not all(0 <= k < grid.channels for k in (hit.first, hit.first + hit.displacement)):
        raise ValueError("track endpoint outside the supplied grid")
    half = abs(grid.channel_step_mhz) / 2
    regions = []
    previous = None
    for row in range(grid.rows):
        channel = hit.first + round(row / (grid.rows - 1) * hit.displacement)
        stop = start_s + (row + 1) * grid.integration_seconds
        if channel == previous:
            regions[-1][1] = stop
        else:
            center = grid.first_channel_mhz + channel * grid.channel_step_mhz
            regions.append([start_s + row * grid.integration_seconds, stop, center - half, center + half])
            previous = channel
    return {"kind": "reference_coincident_track" if hit.flagged else "narrowband_track",
            "source": "paired_power", "classification": "unknown", "score": hit.score,
            "priority": "lower" if hit.flagged else "review", "regions": regions}


@dataclass(frozen=True)
class ScrollingWaterfall:
    """Pixel geometry of a waterfall that scrolls up, with the newest row at the bottom.

    Row ``rows - 1`` ends at the current time and each row spans ``row_s``
    seconds. Column 0 starts at ``low_mhz`` and the last column ends at
    ``high_mhz``. Set ``flipped`` when column 0 holds the highest frequency.
    """

    rows: int
    columns: int
    row_s: float
    low_mhz: float
    high_mhz: float
    flipped: bool = False

    def __post_init__(self):
        if self.rows <= 0 or self.columns <= 0:
            raise ValueError("rows and columns must be positive")
        if self.row_s <= 0:
            raise ValueError("row_s must be positive")
        if self.high_mhz <= self.low_mhz:
            raise ValueError("high_mhz must exceed low_mhz")

    def column(self, mhz):
        """Return the fractional column of a frequency."""
        x = (mhz - self.low_mhz) / (self.high_mhz - self.low_mhz) * self.columns
        return self.columns - x if self.flipped else x

    def row(self, now_s, time_s):
        """Return the fractional row of a time, given the time of the newest row's end."""
        return self.rows - (now_s - time_s) / self.row_s

    def box(self, now_s, start_s, stop_s, low_mhz, high_mhz, label="", color=None):
        """Return a Frame box for a region, or ``None`` when it is off screen."""
        top = self.row(now_s, min(start_s, stop_s))
        bottom = self.row(now_s, max(start_s, stop_s))
        left, right = sorted((self.column(low_mhz), self.column(high_mhz)))
        top, bottom = max(top, 0.0), min(bottom, float(self.rows))
        left, right = max(left, 0.0), min(right, float(self.columns))
        if bottom <= top or right <= left:
            return None
        box = {"x": left, "y": top, "width": right - left, "height": bottom - top,
               "color": list(color or DEFAULT_COLOR)}
        if label:
            box["label"] = label
        return box

    def boxes(self, now_s, events, colors=CLASSIFICATION_COLORS):
        """Return the visible Frame boxes for every region of every event.

        The first visible box of each event carries the event's ``kind`` as its
        label, and boxes take their color from the event's ``classification``.
        """
        result = []
        for event in events:
            color = colors.get(event.get("classification"), DEFAULT_COLOR)
            label = event.get("kind", "")
            for region in event.get("regions", ()):
                box = self.box(now_s, *region, label=label, color=color)
                if box is not None:
                    result.append(box)
                    label = ""
        return result


def structure_events(evidence):
    """Return review labels for one requested region on its observation clock."""
    from .voltage import LookupStatus
    if evidence.status != LookupStatus.COMPLETE or evidence.probe_error or not evidence.probe_result:
        return []
    req = evidence.request
    fs = req.stream.sample_rate_hz
    h = evidence.probe_result
    labels = []
    sweep = h["sweep"] or h["masked_sweep"]
    if sweep:
        method = "sweep" if h["sweep"] else "masked sweep"
        labels.append(f"{method} {sweep['slope_hz_s']:+.0f} Hz/s {1000*sweep['period_s']:.1f} ms")
    if h["comb"]:
        labels.append(f"comb {h['comb']['spacing_hz']:.2f} Hz")
    if h["ofdm"]:
        labels.append(f"OFDM-like {h['ofdm']['useful_samples']}+{h['ofdm']['prefix_samples']} samples")
    if not labels:
        return []
    return [{"kind": " / ".join(labels), "source": "voltage_structure",
             "candidate_id": req.candidate_id, "classification": "unknown", "priority": "review",
             "regions": [[req.first_sample/fs, req.stop_sample/fs, req.low_hz/1e6, req.high_hz/1e6]]}]
