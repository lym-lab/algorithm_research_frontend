"""Blind synchronization for the unchanged 128x128 Table 7 IF/thumbnail watermark."""
import io
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.fft import irfft, rfft, rfftfreq
from scipy.signal import correlate, welch
from table7_fixed import positions
from table7_if_layers import checksum_sites, extract as fixed_reader, straight_edges
from table7_layers import FS, N, channel, high_read, low_read, rng, signs, wavfile


def pilot_wave(key, image=None):
    bins, direction, _ = channel(key, "high")
    known = signs(key).astype(float)
    if image is None:
        known[:-32] = 0.
    else:
        known[:-32] *= 2. * image.ravel().astype(float) - 1.
    spectrum = np.zeros(N // 2 + 1, complex)
    spectrum[bins] = direction * known[:, None]
    return irfft(spectrum, n=N, norm="ortho")


def band_observation(y):
    freq, power = welch(y, fs=FS, nperseg=512, average="median")
    active = (freq > 11400) & (freq < 19000)
    weights = active / np.maximum(power, max(np.median(power[active]) * .2, 1e-10))
    weight = np.interp(rfftfreq(len(y), 1 / FS), freq, weights)
    return irfft(rfft(y) * weight, n=len(y))


def pilot_detector(key):
    bins, direction, _ = channel(key, "high")
    bins = bins[-32:]
    carrier = direction[-32:].conj() * signs(key)[-32:, None]

    def strength(wave):
        chips = rfft(wave)[bins] * carrier
        return float(np.sqrt(2.) * chips.real.sum() / max(np.linalg.norm(chips), 1e-12))
    return strength


def read_coarse(y, key):
    spec = rfft(y, norm="ortho")
    high, _, _ = high_read(spec, key)
    low, _, _ = low_read(spec, key)
    return straight_edges(high + low)


def tempo_backproject(y, obs, template, ratio):
    hop, radius = 1024, 2304
    # Atempo can end a few samples beyond the nominal grid, depending on its
    # last splice. Keep both the search and overlap-add windows inside storage.
    pad = 3 * hop + radius + max(0, int(np.ceil(len(y) / ratio)) - N)
    ref = np.pad(template, pad)
    signal = np.pad(obs, (hop, 2 * hop))
    samples = np.pad(y, (hop, 2 * hop))
    window = np.hanning(2 * hop + 1)[:-1]
    result = np.zeros_like(ref)
    for center in range(0, len(y), hop):
        nominal = int(round(center / ratio))
        start = nominal - radius - hop + pad
        block = signal[center:center + 2 * hop] * window
        match = correlate(ref[start:start + 2 * (radius + hop)], block, mode="valid", method="fft")
        j = int(np.argmax(match))
        confidence = match[j] / max(1e-12, np.std(match))
        at = start + j
        weight = min(1., max(0., (confidence - 3.) / 3.))
        result[at:at + 2 * hop] += weight * window * samples[center:center + 2 * hop]
    return result[pad:pad + N]


def tempo_image(y, key, ratio):
    obs = band_observation(y)
    pilot = pilot_wave(key)
    reconstructed = tempo_backproject(y, obs, pilot, ratio)
    image = read_coarse(reconstructed, key)
    for _ in range(2):
        template = pilot_wave(key, image)
        reconstructed = tempo_backproject(y, obs, template, ratio)
        update = read_coarse(reconstructed, key)
        if np.array_equal(image, update):
            break
        image = update
    return image


def deletion_phases(y, period):
    if period <= 10:
        return range(period)
    stride = period - 1
    delta = abs(np.diff(y))
    jump = np.minimum(delta / (1 + .5 * (np.roll(delta, 1) + np.roll(delta, -1))), 6.)
    phase = np.arange(len(jump)) % stride
    mean = np.bincount(phase, weights=jump) / np.bincount(phase)
    return sorted({0, period - 1, *(int(j) + 1 for j in np.argsort(mean)[-3:])})


def length_candidates(y):
    missing = N - len(y)
    if 0 < missing < N:
        yield "prefix-crop", np.pad(y, (missing, 0))
        yield "suffix-crop", np.pad(y, (0, missing))
    t = np.arange(N)
    for period in (10, 100, 1000):
        if missing == N // period:
            for phase in deletion_phases(y, period):
                keep = t % period != phase
                yield f"deletion-{period}-phase-{phase}", np.interp(t, t[keep], y)


def read_fixed(pcm, key, output):
    buf = io.BytesIO()
    wavfile.write(buf, FS, np.clip(pcm, -32768, 32767).astype("int16"))
    buf.seek(0)
    return fixed_reader(buf, key, output)


def extract(wav, key, output):
    rate, pcm = wavfile.read(wav)
    if pcm.dtype == np.int32 and not np.any(pcm & 65535):
        pcm = (pcm >> 16).astype(np.int16)
    if rate != FS or pcm.ndim != 1 or pcm.dtype != np.int16:
        raise ValueError("Expected 44.1 kHz mono PCM16 or losslessly upconverted PCM")
    y = pcm.astype(float)
    if len(y) == N:
        # Check the pre-existing keyed header before attempting a reversible transform.
        _, sites = positions(N)
        check = checksum_sites(key, sites)[32:]
        header = rng(key, "if-header").integers(0, 2, 32)
        if np.count_nonzero((pcm[check] & 1) != header) <= 2 and pilot_detector(key)(y) < -9.:
            return "invert " + read_fixed(-y, key, output)
        swapped = pcm.reshape(-1, 2)[:, ::-1].ravel()
        if np.array_equal(swapped[check] & 1, header) and not np.array_equal(pcm[check] & 1, header):
            return "exchange " + read_fixed(swapped, key, output)
        return "identity " + fixed_reader(wav, key, output)
    if not .65 * N <= len(y) <= 1.15 * N:
        raise ValueError("Length outside the supported Table 8 range")
    strength_of = pilot_detector(key)
    best, aligned, name = -np.inf, None, ""
    for label, candidate in length_candidates(y):
        strength = strength_of(candidate)
        if strength > best:
            best, aligned, name = strength, candidate, label
    if best > 9.:
        coarse = read_coarse(aligned, key)
        mode = f"{name} pilot={best:.2f}"
    else:
        ratio = .9 if len(y) < N else 1.1
        if abs(len(y) / N - ratio) > .006:
            raise ValueError("Could not synchronize a supported crop, periodic deletion or tempo change")
        coarse = tempo_image(y, key, ratio)
        mode = f"tempo-{ratio}"
    Image.fromarray((coarse.repeat(8, 0).repeat(8, 1) * 255).astype(np.uint8)).convert("1").save(output)
    return mode


if __name__ == "__main__":
    print(extract(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])))
