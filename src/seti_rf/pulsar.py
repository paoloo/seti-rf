"""Targeted incoherent pulsar search on detected power, separately per station."""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d


@dataclass
class Station:
    normalized: np.ndarray
    rejected: np.ndarray
    channels: np.ndarray
    impulses: np.ndarray

    @property
    def cleaned(self):
        """Limit single-cell influence and remove slow variations per channel."""
        z = np.clip(self.normalized.T.copy(), -5, 5)
        z[self.rejected.T] = 0
        z -= uniform_filter1d(z, size=151, axis=1)
        z[self.rejected.T] = 0
        return z.T


def screen(power):
    """Mask hot/nonsensitive channels and simultaneous broadband impulses.

    Input is nonnegative integrated power [time, frequency], NaN for gaps.
    Retain isolated bright pixels so swept pulses can survive.
    """
    x = np.asarray(power, dtype=np.float32)
    if x.ndim != 2 or min(x.shape) < 8:
        raise ValueError("need at least eight integrations and eight channels")
    sample = x[::max(1, len(x) // 8192)]
    med = np.nanmedian(sample, axis=0)
    scale = 1.4826 * np.nanmedian(abs(sample - med), axis=0)
    valid = np.isfinite(med) & (med > 0) & np.isfinite(scale) & (scale > 0)
    if not valid.any():
        raise ValueError("no usable channels")
    level = np.where(valid, med, np.median(med[valid]))
    floor = median_filter(level, size=17, mode="reflect")
    scatter = scale / level
    channels = (~valid | (level > 3 * floor) | (level < floor / 3)
                | (scatter > 3 * np.median(scatter[valid])))
    if channels.all():
        raise ValueError("all channels masked")
    # A steady additive carrier raises the mean without a proportional
    # increase in thermal fluctuations. Compare fractional scatter locally.
    relative = np.where(valid, scatter, np.median(scatter[valid]))
    channels |= relative < 0.5 * median_filter(relative, size=17, mode="reflect")
    z = (x - level) / np.where(valid, scale, 1)
    missing = ~np.isfinite(z) | ~valid
    z[missing] = 0
    channels |= (z > 6).mean(axis=0) > 0.01
    if channels.all():
        raise ValueError("all channels contaminated")
    # Require simultaneous excess across the band. A dispersed pulse
    # normally occupies only a small fraction of channels at a time.
    band = z[:, ~channels]
    impulses = ((band > 5).mean(axis=1) >= 0.25) | ((band > 1).mean(axis=1) >= 0.5)
    rejected = missing | channels | impulses[:, None]
    return Station(z, rejected, channels, impulses)


def delays(mhz, dt, dm):
    """Integer samples relative to the highest frequency. DM in pc cm^-3."""
    f = np.asarray(mhz, dtype=float)
    if (f.ndim != 1 or not f.size or not np.isfinite(f).all() or min(f) <= 0
            or not np.isfinite([dt, dm]).all() or dt <= 0 or dm < 0):
        raise ValueError("invalid frequencies, sample time or dispersion measure")
    return np.rint(4148.808 * dm * (f**-2 - f.max()**-2) / dt).astype(int)


def dedisperse(values, mhz, dt, dm):
    """Sum standardized channels without wrapping the ends. Masked cells are zero."""
    shifts = delays(mhz, dt, dm)
    if values.ndim != 2 or values.shape[1] != shifts.size:
        raise ValueError("expected time by frequency array")
    n = len(values) - shifts.max()
    if n <= 0:
        raise ValueError("dispersion exceeds observation")
    series = np.zeros(n, dtype=np.float64)
    for row, shift in zip(np.ascontiguousarray(values.T), shifts):
        series += row[shift:shift+n]
    return series


def fold(series, dt, period, bins=128):
    """Return mean phase profile and peak contrast in robust profile scatter units."""
    if not np.isfinite([dt, period]).all() or dt <= 0 or period <= dt or bins < 4:
        raise ValueError("invalid sampling or period")
    phase = (np.arange(len(series)) * (dt / period * bins)).astype(np.int64) % bins
    counts = np.bincount(phase, minlength=bins)
    if not counts.all():
        raise ValueError("empty phase bins")
    profile = np.bincount(phase, weights=series) / counts
    centered = profile - np.median(profile)
    noise = 1.4826 * np.median(abs(centered))
    return profile, float(centered.max() / noise) if noise else 0.0


def search(values, mhz, dt, periods, dms, nominal_dm):
    """Scan periods at nominal DM, then DMs at the winning period. Not a p-value."""
    data = np.ascontiguousarray(values.T).T
    series = dedisperse(data, mhz, dt, nominal_dm)
    period_scores = [(float(p), fold(series, dt, p)[1]) for p in periods]
    period = max(period_scores, key=lambda pair: pair[1])[0]
    dm_scores = [(float(d), fold(dedisperse(data, mhz, dt, d), dt, period)[1])
                 for d in dms]
    dm = max(dm_scores, key=lambda pair: pair[1])[0]
    return dict(period=period, dm=dm, periods=period_scores, dms=dm_scores)


def compare_sites(first, second, dt, period, gate=0.04):
    """Compare pulse energies at two sites on a common dedispersed time grid.

    Use a shared folded peak and circularly slide by whole turns to retain
    periodicity in the controls. Gate is the half-width in turns. No clock
    fitting or geometric delay correction is performed.
    """
    if not 0 < gate < 0.25:
        raise ValueError("invalid pulse gate")
    n = min(len(first), len(second))
    profiles = [fold(a[:n], dt, period)[0] for a in (first, second)]
    if n * dt < 12 * period or any(np.std(p) == 0 for p in profiles):
        raise ValueError("need at least twelve turns with variable power")
    peak = (np.argmax(sum(p / p.std() for p in profiles)) + 0.5) / 128
    turns = np.arange(n) * (dt / period) - peak
    index = np.rint(turns).astype(int)
    on = abs(turns - index) <= gate
    groups = index[on] + 1
    counts = np.bincount(groups)[2:-1]
    if not counts.all():
        raise ValueError("gate undersampled")

    def energy(a):
        e = np.bincount(groups, weights=a[:n][on])[2:-1] / counts
        e -= uniform_filter1d(e, 31)
        norm = np.linalg.norm(e)
        if not np.isfinite(norm) or norm == 0:
            raise ValueError("no pulse energy variation")
        return e / norm

    a, b = energy(first), energy(second)
    correlations = np.fft.ifft(np.fft.fft(a) * np.fft.fft(b).conj()).real
    return dict(phase=float(peak), turns=len(a), aligned=float(correlations[0]),
                max_slide=float(correlations[1:].max()),
                slides_at_least_aligned=int(sum(correlations[1:] >= correlations[0])))
