"""Blind offset-quadrature timing evidence in a complex voltage window."""
from dataclasses import dataclass

import numpy as np
from scipy.fft import fft


@dataclass(frozen=True)
class OffsetQuadrature:
    offset_hz: float
    symbol_rate_hz: float
    pair_contrast: float
    fourth_contrast: float


def _lines(x):
    # Parseval gives the rms FFT amplitude without sorting a large array.
    mag = abs(fft(x))
    floor = np.sqrt(np.sum(abs(x)**2, dtype=np.float64))
    return mag, floor


def search_oqpsk(samples, sample_rate_hz):
    """Look for the two clock lines in x² and their sum in x⁴.

    Assumes a single dominant signal and unwrapped second-order lines
    (2*abs(offset) + symbol_rate < sample_rate/2). The fourth harmonic
    may wrap. Returned contrasts are amplitude ratios, not probabilities.
    """
    x = np.asarray(samples)
    if (x.ndim != 1 or len(x) < 512 or not np.iscomplexobj(x)
            or not np.isfinite(x).all()):
        raise ValueError("need at least 512 finite complex samples")
    if not np.isfinite(sample_rate_hz) or sample_rate_hz <= 0:
        raise ValueError("expected a positive finite sample rate")
    n = len(x)
    scale = max(float(abs(x.real).max()), float(abs(x.imag).max()))
    if not scale:
        return None
    x = x / x.real.dtype.type(scale)
    squared = x*x
    mag, rms = _lines(squared)
    i = int(mag.argmax())
    peak = mag[i]
    # Exclude adjacent leakage bins, including across the DFT boundary.
    exclusion = (i + np.arange(-8, 9)) % n
    saved = mag[exclusion]
    mag[exclusion] = 0
    j = int(mag.argmax())
    mag[exclusion] = saved
    pair = float(mag[j] / rms)
    if pair < 8:
        return None
    a, b = sorted((k + n//2) % n - n//2 for k in (i, j))
    rate = (b-a)/2
    if rate < 32 or min(a+n/2, n/2-b) < 8:
        return None
    # A band-limited random process can be far above the full-band rms.
    # Check both lines against nearby bins before claiming a clock.
    neighbors = np.r_[-64:-8, 9:65]
    for k, value in ((i, peak), (j, mag[j])):
        local = mag[(k + neighbors) % n]
        if value < 6 * np.sqrt(np.mean(local**2)):
            return None
    del mag
    fourth, rms4 = _lines(squared*squared)
    k = int(fourth.argmax())
    score = float(fourth[k] / rms4)
    if score < 8 or abs((k-a-b+n//2) % n - n//2) > 1:
        return None
    del fourth, squared
    # Two unmodulated lines can also generate mixing products.
    raw, rms1 = _lines(x)
    if raw.max() > .25 * np.sqrt(n) * rms1:
        return None
    # Wrapping either clock line shifts the inferred center by a multiple
    # of fs/4. Check the candidate against those aliases in the input PSD.
    def energy(center):
        width = min(int(rate), n//4)
        start = (round(center) - width//2) % n
        end = start + width
        total = np.sum(raw[start:end]**2, dtype=np.float64)
        if end > n:
            total += np.sum(raw[:end-n]**2, dtype=np.float64)
        return total

    center = (a+b)/4
    if energy(center) <= max(energy(center + k*n/4) for k in (1, 2, 3)):
        return None
    df = float(sample_rate_hz)/n
    return OffsetQuadrature(center*df, rate*df, pair, score)
