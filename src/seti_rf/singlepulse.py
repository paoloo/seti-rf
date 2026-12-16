"""Incoherent single-pulse search on time by frequency power. No folding."""
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import maximum_filter1d
from .pulsar import screen, delays


@dataclass(frozen=True)
class Pulse:
    time: float  # seconds at the highest channel
    dm: float
    width: float  # seconds
    score: float  # robust boxcar contrast
    middle: float  # seconds at the midpoint of the sweep in inverse frequency squared


def cluster(hits):
    """Keep the strongest of overlapping boxcars and neighbouring DM trials."""
    kept = []
    for hit in sorted(hits, key=lambda h: -h.score):
        if any(abs(hit.dm - h.dm) <= 1 and
               abs(hit.middle - h.middle) <= max(.05, hit.width, h.width) for h in kept):
            continue
        kept.append(hit)
    return sorted(kept, key=lambda h: h.time)


def search_block(power, mhz, dt, *, start=0., dms=None, widths=(1, 2, 4, 8, 16, 32),
                 threshold=7., samples=None, diagnostic=None):
    """Search full-band sweeps with common exposure across DMs.

    Supply future samples for the longest sweep and widest boxcar.
    Each sample denotes a possible boxcar start. Scores use local noise
    within the block and are not false-alarm probabilities.
    """
    dms = np.arange(1001)/20 if dms is None else np.asarray(dms, dtype=float)
    if dms.ndim != 1 or not len(dms) or not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("invalid search grid or threshold")
    if not widths or any(not isinstance(w, (int, np.integer)) or w <= 0 for w in widths):
        raise ValueError("invalid boxcar widths")
    shifts = np.array([delays(mhz, dt, d) for d in dms])
    if power.ndim != 2 or power.shape[1] != shifts.shape[1]:
        raise ValueError("expected time by frequency data")
    max_samples = len(power) - int(shifts.max()) - max(widths) + 1
    n = max_samples if samples is None else samples
    if not 128 <= n <= max_samples:
        raise ValueError("insufficient full-band data")
    if diagnostic is not None and diagnostic.shape != (len(dms), n):
        raise ValueError("invalid diagnostic plane shape")
    data = np.ascontiguousarray(screen(power).cleaned.T)
    length = n + max(widths) - 1
    series = np.empty(length, dtype=np.float32)
    integral = np.zeros(length+1)
    hits = []
    for j, (dm, offsets) in enumerate(zip(dms, shifts)):
        series.fill(0)
        for row, k in zip(data, offsets):
            series += row[k:k+length]
        np.cumsum(series, dtype=float, out=integral[1:])
        sums = np.stack([integral[w:w+n] - integral[:n] for w in widths])
        sums -= np.median(sums, axis=1, keepdims=True)
        sigma = 1.4826 * np.median(abs(sums), axis=1, keepdims=True)
        sums /= np.where(sigma > 0, sigma, np.inf)
        best = sums.max(axis=0)
        if diagnostic is not None:
            diagnostic[j] = best
        if best.max() < threshold:
            continue
        for i in np.flatnonzero((best >= threshold) & (best == maximum_filter1d(best, 9))):
            w = widths[sums[:, i].argmax()]
            t = float(start + (i + (w-1)/2)*dt)
            hits.append(Pulse(t, float(dm), float(w*dt), float(best[i]),
                              float(t + offsets.max()*dt/2)))
    return cluster(hits)


def match(first, second, *, tolerance=.020, dm_tolerance=.15, shift=0.):
    """One-to-one matching of corrected mid-sweep times, closest pairs first."""
    edges = []
    for i, a in enumerate(first):
        for j, b in enumerate(second):
            delta = abs(a.middle - b.middle - shift)
            if delta <= tolerance and abs(a.dm-b.dm) <= dm_tolerance + 1e-10:
                edges.append((delta, i, j))
    used_a, used_b, pairs = set(), set(), []
    for _, i, j in sorted(edges):
        if i not in used_a and j not in used_b:
            used_a.add(i)
            used_b.add(j)
            pairs.append((first[i], second[j]))
    return sorted(pairs, key=lambda p: p[0].time)
