"""Modulation evidence and protocol probes on a single RF candidate's voltages."""
from dataclasses import asdict

import numpy as np

from seti_rf.signal import detect
from sigint.ham import morse, pocsag, psk31


def _keying(base, fs):
    """Test whether a narrow component switches amplitude or reverses phase."""
    # Eight measurements per PSK31 symbol. Boxcar means reject broadband noise.
    block = max(1, round(fs / 250))
    count = len(base) // block
    if count < 32:
        return None, False
    z = base[:count * block].reshape(count, block).mean(axis=1)
    power = np.mean(abs(z)**2)
    if power <= 0:
        return None, False
    # BPSK sign cancels on squaring. Estimate twice the tuning offset from
    # the narrow spectral line and rotate the constellation onto its real axis.
    nfft = 4 * count
    hz = np.fft.fftfreq(nfft, block / fs)
    selected = np.flatnonzero(abs(hz) <= 16)
    peaks = abs(np.fft.fft(z**2, nfft))
    doubled = hz[selected[np.argmax(peaks[selected])]]
    corrected = z * np.exp(-1j * np.pi * doubled * np.arange(count) * block/fs)
    moment = np.mean(corrected**2)
    if abs(moment) / power < .65:
        return None, False
    projected = (corrected * np.exp(-.5j * np.angle(moment))).real
    threshold = .35 * np.quantile(abs(projected), .9)
    active = np.flatnonzero(abs(projected) > threshold)
    levels = np.sign(projected[active])
    reversals = np.count_nonzero(np.diff(levels))
    if reversals >= 4 and min(np.mean(levels > 0), np.mean(levels < 0)) > .06:
        boundaries = np.flatnonzero(np.diff(levels))
        times = (active[boundaries] + active[boundaries+1]) * block / (2*fs)
        clock = abs(np.mean(np.exp(2j * np.pi * 31.25 * times)))
        return "PSK-like", bool(clock >= .65)
    if reversals < 4 and np.mean(abs(projected) < threshold) >= .18:
        return "OOK", False
    return None, False


def _paging_tones(base, fs):
    """Compare energy in the two paging tones over nominal 1200-baud symbols."""
    n = round(fs / 1200)
    if n < 4 or len(base) < 32 * n:
        return False
    kernel = np.exp(-2j * np.pi * 2000 * np.arange(n)/fs)
    for offset in (0, n//2):
        count = (len(base) - offset) // n
        blocks = base[offset:offset + n*count].reshape(count, n)
        a, b = abs(blocks @ kernel)**2, abs(blocks @ kernel.conj())**2
        energy = float(n * np.sum(abs(blocks)**2))
        if (energy > 0 and np.maximum(a,b).sum() / energy > .42
                and .13 < np.mean(a > b) < .87
                and abs(a-b).sum() > .58 * (a+b).sum()):
            return True
    return False


def _psk_text(base, fs):
    """Recover differential Varicode using the phase with highest symbol energy."""
    n = round(fs/31.25)
    if n < 2 or len(base) < 5*n:
        return None
    # Known-mode cutouts can start at an arbitrary sample. Keep padding at
    # both ends so a symbol straddling the first/last integration is available.
    prefix = np.zeros(n, complex)
    padded = np.r_[prefix, base, prefix]
    best_score = -1.
    for offset in np.unique(np.linspace(0, n-1, 32, dtype=int)):
        count = (len(padded)-offset)//n
        symbols = padded[offset:offset+count*n].reshape(count,n).mean(axis=1)
        score = np.sum(abs(symbols)**2)
        if score > best_score:
            best, best_score = symbols, score
    floor = .25 * np.median(abs(best))
    valid = np.flatnonzero(abs(best) > floor)
    if len(valid) < 3:
        return None
    s = best[valid[0]:valid[-1]+1]
    steps = s[1:] * s[:-1].conj()
    # The square also removes differential bit polarity from the frequency estimate.
    residual = np.angle(np.sum(steps**2))/2
    bits = "".join(np.where((steps*np.exp(-1j*residual)).real >= 0,"1","0"))
    text, errors = psk31.bits_to_text(bits)
    return psk31.PSKMessage(text, "PSK31", fs/4, errors) if text else None


def probe_modulation(cutout):
    """Channelize a bounded IQ cutout, classify it, and report decoder evidence.

    The request midpoint supplies the tuning. Morse and PSK31 text are
    hypotheses. POCSAG's 1200-baud profile checks sync and address parity/BCH.
    The enclosing replay retains the candidate regardless of the probe result.
    """
    req = cutout.request
    fs = req.stream.sample_rate_hz
    width = req.high_hz - req.low_hz
    if not 0 < width < fs / 2:
        raise ValueError("specify a candidate bandwidth greater than zero and below half the sample rate")
    if len(cutout.samples) < 512:
        raise ValueError("modulation analysis needs at least 512 IQ samples")
    if not np.all(np.isfinite(cutout.samples)):
        raise ValueError("modulation analysis needs finite IQ samples")
    midpoint = req.low_hz + width / 2
    center = midpoint - req.stream.center_hz
    x = cutout.samples if req.stream.sideband == 1 else cutout.samples.conj()
    t = np.arange(len(x)) / fs
    base = x * np.exp(-2j * np.pi * center * t)
    spectrum = np.fft.fft(base)
    spectrum[np.abs(np.fft.fftfreq(len(x), 1/fs)) > width / 2] = 0
    # Shift the selected physical band above DC for the audio demodulators.
    carrier = fs / 4
    selected = np.fft.ifft(spectrum)
    oscillator = np.exp(2j * np.pi * carrier * t)
    audio = (selected * oscillator).real
    verdict = detect.classify_modulation(audio, fs)
    # Inspect symbol structure before deciding which decoder to try first.
    narrow = spectrum.copy()
    narrow[np.abs(np.fft.fftfreq(len(x), 1/fs)) > 100] = 0
    narrow = np.fft.ifft(narrow)
    keying, psk_clock = _keying(narrow, fs)
    paging = width > 4000 and _paging_tones(selected, fs)
    family = "FSK" if paging else keying or verdict.label
    if family == "OOK":
        order = ["morse", "psk31", "pocsag1200"]
    elif family == "FSK":
        order = ["pocsag1200", "psk31", "morse"]
    else:
        order = ["psk31", "pocsag1200", "morse"]
    results = {}
    for mode in order:
        if mode == "pocsag1200":
            if width <= 4000:
                continue
            message = pocsag.decode(audio, fs, base_hz=carrier)
        elif mode == "psk31":
            message = (_psk_text(narrow, fs) if keying == "PSK-like"
                       else psk31.decode(audio, fs, carrier_hz=carrier))
        else:
            message = morse.decode((narrow * oscillator).real if keying == "OOK" else audio, fs)
        if message is not None:
            fields = asdict(message)
            if mode == "psk31":
                fields.pop("carrier_hz")  # internal audio IF
            results[mode] = {"evidence": "checked_address" if mode == "pocsag1200" else "text_hypothesis",
                             "supported": (mode == "pocsag1200" or (mode == "morse" and family == "OOK" and keying == "OOK"
                                                                  and len(set(message.text.strip())) >= 2)
                                           or (mode == "psk31" and family == "PSK-like" and psk_clock)),
                             **fields}
    return {"family": family, "spectral_family": verdict.label, "psk31_clock": psk_clock, "features": verdict.features,
            "low_hz": req.low_hz, "high_hz": req.high_hz,
            "decoder_order": [mode for mode in order if mode != "pocsag1200" or width > 4000],
            "decodes": results}


def compare_modulation_evidence(target, reference):
    """Compare modulation probes for synchronized candidate boxes on distinct beams.

    Supply VoltageEvidence from VoltageHistory.annotate(request, probe_modulation).
    Sample indices on both streams must refer to the same observation clock.
    A missing cutout or failed decoder leaves coincidence unevaluated (None).
    """
    from seti_rf.voltage import LookupStatus

    def window(evidence):
        req = evidence.request
        return (req.stream.observation, req.stream.polarization, req.stream.sample_rate_hz,
                req.first_sample, req.stop_sample, req.low_hz, req.high_hz)

    if target.request.stream.beam == reference.request.stream.beam or window(target) != window(reference):
        raise ValueError("expected distinct beams on the same observation, polarization, sample interval and RF band")

    def supported(evidence):
        if evidence.status != LookupStatus.COMPLETE or evidence.probe_error or evidence.probe_result is None:
            return None
        decodes = evidence.probe_result["decodes"]
        payloads = {}
        for mode, fields in decodes.items():
            if not fields.get("supported") or not fields.get("text"):
                continue
            address = fields.get("address") if mode == "pocsag1200" else None
            if mode == "pocsag1200" and address is None:
                continue
            payloads[mode] = (fields["text"], address)
        return payloads

    on, off = supported(target), supported(reference)
    matches = None if on is None or off is None else sorted(mode for mode in on if on[mode] == off.get(mode))
    return {"target": on, "reference": off, "matching_protocols": matches}
