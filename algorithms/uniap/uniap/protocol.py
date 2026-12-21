"""Explicit digital-domain protocol choices and reproducibility helpers."""
import hashlib
import json
from pathlib import Path
import math
import torch
from .audio import character_error_rate


def band_limit(wave, low=0., high=4000., rate=16000):
    """Differentiable ideal FFT bandpass. Filter design is an implementation choice."""
    if not 0 <= low < high <= rate / 2:
        raise ValueError("invalid passband")
    frequencies = torch.fft.rfftfreq(wave.shape[-1], 1 / rate, device=wave.device)
    mask = (frequencies >= low) & (frequencies <= high)
    return torch.fft.irfft(torch.fft.rfft(wave) * mask, n=wave.shape[-1])


def initialize_chunk(length, device, kind="white", wav=None):
    if kind == "wav":
        if wav is None:
            raise ValueError("wav initialization requires --init-wav")
        from .data import read_wave
        initial = read_wave(wav, device)
        if initial.numel() != length:
            raise ValueError("initialization WAV must have exactly chunk-samples samples; prepare it explicitly")
        return initial
    if kind == "zero":
        return torch.zeros(length, device=device)
    if kind != "white":
        raise ValueError("unknown initialization")
    return torch.randn(length, device=device)


def load_checkpoint(path, device="cpu"):
    return torch.load(path, map_location=device, weights_only=True)


def save_checkpoint(path, payload):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dataset_identity(rows):
    """Hash audio bytes as well as ids/texts; detect copied files across splits."""
    result = {}
    for row in rows:
        result[row["id"]] = {"audio_sha256": file_hash(row["audio"]), "text": row["text"]}
    return result


def check_test_separation(config, test_rows):
    ids = set(config.get("train_identity", {}))
    hashes = {r["audio_sha256"] for r in config.get("train_identity", {}).values()}
    if not ids:
        raise ValueError("checkpoint lacks training content hashes; retrain or use original-manifest check")
    for row in test_rows:
        if row["id"] in ids or file_hash(row["audio"]) in hashes:
            raise ValueError("test sample overlaps training by ID or audio content: " + row["id"])


def edit_distance(a, b):
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]


def metrics(reference, hypothesis):
    words = reference.split()
    return {"cer": character_error_rate(reference, hypothesis),
            "character_edits": edit_distance(reference, hypothesis), "reference_characters": len(reference),
            "word_edits": edit_distance(words, hypothesis.split()), "reference_words": len(words)}


def summarize(records):
    grouped = {}
    for record in records:
        grouped.setdefault(record["condition"], []).append(record)
    result = {}
    for name, rows in grouped.items():
        snrs = [r["snr_db"] for r in rows if r.get("snr_db") is not None]
        chars = sum(r["reference_characters"] for r in rows)
        words = sum(r["reference_words"] for r in rows)
        result[name] = {"samples": len(rows), "mean_utterance_cer": sum(r["cer"] for r in rows) / len(rows),
                        "corpus_cer": sum(r["character_edits"] for r in rows) / chars,
                        "corpus_wer": sum(r["word_edits"] for r in rows) / words if words else None,
                        "jsr_strict_cer_gt_0_5": sum(r["cer"] > .5 for r in rows) / len(rows),
                        "mean_snr_db": sum(snrs) / len(snrs) if len(snrs) == len(rows) else None}
    return result


def noise_like(clean, kind):
    white = torch.randn_like(clean)
    if kind == "white":
        return white
    if kind == "pink":
        bins = torch.arange(clean.numel() // 2 + 1, device=clean.device, dtype=clean.dtype)
        scale = bins.clamp_min(1).rsqrt()
        scale[0] = 0
        return torch.fft.irfft(torch.fft.rfft(white) * scale, n=clean.numel())
    raise ValueError("unknown noise kind")


def match_energy(noise, target):
    norm = noise.norm()
    if norm == 0:
        raise ValueError("cannot match energy of zero noise")
    return noise * (target.norm() / norm)


def rir_convolve(wave, rir):
    """Causal convolution, retain original duration (documented EOT choice)."""
    size = wave.numel() + rir.numel() - 1
    return torch.fft.irfft(torch.fft.rfft(wave, n=size) * torch.fft.rfft(rir, n=size), n=size)[:wave.numel()]


def load_rirs(manifest, device):
    if manifest is None:
        return []
    import soundfile as sf
    path = Path(manifest)
    result = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        samples, rate = sf.read(str(path.parent / line.strip()), dtype="float32")
        if rate != 16000 or samples.ndim != 1 or not len(samples):
            raise ValueError("RIR must be nonempty mono 16kHz WAV")
        rir = torch.tensor(samples, device=device)
        if not torch.isfinite(rir).all() or rir.abs().sum() == 0:
            raise ValueError("invalid RIR")
        result.append(rir / rir.abs().sum())
    if not result:
        raise ValueError("empty RIR manifest")
    return result
