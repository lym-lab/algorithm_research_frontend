"""T514: measure the demo WAVs and prove what the browser actually receives.

No audio is changed here. The audit separates three questions: is the file
format valid, do the web bytes equal the source bytes, and is the content a
clear human voice or a deliberately noisy synthetic signal.
"""
from __future__ import annotations

import hashlib
import json
import os
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf

REPO = Path(__file__).resolve().parents[1]
FRONTEND = Path(os.environ.get("A045_FRONTEND_DIR", "/root/research/a045-frontend"))
SAMPLES = FRONTEND / "public" / "samples" / "a045"
PREVIEW = (os.environ.get("A045_APP_URL") or "http://127.0.0.1:4173").rstrip("/")
OUT = REPO / "evidence" / "stage5" / "sample_audio_audit.json"
INTERNAL_REFERENCE = REPO / "data" / "utterance" / "speech_6s.wav"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def measure(data: bytes) -> dict:
    import io

    samples, rate = sf.read(io.BytesIO(data), always_2d=True)
    mono = samples[:, 0].astype(np.float64)
    peak = float(np.max(np.abs(mono))) if mono.size else 0.0
    rms = float(np.sqrt(np.mean(mono ** 2))) if mono.size else 0.0
    power = np.abs(np.fft.rfft(mono * np.hanning(len(mono)))) ** 2
    freqs = np.fft.rfftfreq(len(mono), 1 / rate)
    total = float(power.sum()) or 1.0
    bands = {}
    for low, high in ((0, 300), (300, 1000), (1000, 3000), (3000, 8000)):
        mask = (freqs >= low) & (freqs < high)
        bands[f"{low}-{high}_hz"] = round(float(power[mask].sum() / total), 4)
    positive = power[power > 0]
    flatness = float(np.exp(np.mean(np.log(positive))) / np.mean(positive)) if positive.size else 0.0
    zero_crossings = int(np.sum(np.diff(np.signbit(mono)) != 0))
    return {
        "sample_rate": int(rate),
        "channels": int(samples.shape[1]),
        "frames": int(len(mono)),
        "duration_s": round(len(mono) / rate, 4),
        "peak": round(peak, 6),
        "peak_dbfs": round(float(20 * np.log10(peak + 1e-12)), 3),
        "rms": round(rms, 6),
        "rms_dbfs": round(float(20 * np.log10(rms + 1e-12)), 3),
        "crest_db": round(float(20 * np.log10(peak / (rms + 1e-12))), 3),
        "clipped_samples_ge_0_999": int(np.sum(np.abs(mono) >= 0.999)),
        "dc_offset": round(float(np.mean(mono)), 8),
        "zero_crossings": zero_crossings,
        "spectral_flatness": round(flatness, 6),
        "band_energy_share": bands,
    }


def main() -> None:
    provenance = json.loads((SAMPLES / "provenance.json").read_text(encoding="utf-8"))
    provenance_files = {item["file"]: item for item in provenance["files"]}
    records = []
    checks = {}
    for path in sorted(SAMPLES.glob("*.wav")):
        data = path.read_bytes()
        record = {"file": path.name, "bytes": len(data), "sha256": sha256(data),
                  "measurements": measure(data)}
        entry = provenance_files.get(path.name)
        record["provenance_present"] = entry is not None
        record["provenance_sha256_matches"] = bool(entry and entry.get("sha256") == record["sha256"])
        url = f"{PREVIEW}/samples/a045/{path.name}"
        try:
            with urllib.request.urlopen(url, timeout=30) as response:
                served = response.read()
                record["http"] = {
                    "url": url,
                    "status": response.status,
                    "content_type": response.headers.get("content-type"),
                    "content_length": response.headers.get("content-length"),
                    "bytes": len(served),
                    "sha256": sha256(served),
                    "bytes_equal_source": served == data,
                }
        except Exception as error:  # reported as evidence, not swallowed
            record["http"] = {"url": url, "error": f"{type(error).__name__}: {error}"}
        records.append(record)

    for record in records:
        name = record["file"]
        measurements = record["measurements"]
        checks[f"{name}:16k_mono_6s"] = (
            measurements["sample_rate"] == 16000 and measurements["channels"] == 1
            and measurements["frames"] == 96000)
        checks[f"{name}:no_clipping"] = measurements["clipped_samples_ge_0_999"] == 0
        checks[f"{name}:provenance_sha"] = record["provenance_sha256_matches"]
        checks[f"{name}:http_bytes_equal_source"] = record.get("http", {}).get("bytes_equal_source") is True

    original = next(item for item in records if item["file"] == "original.wav")["measurements"]
    reference = None
    if INTERNAL_REFERENCE.exists():
        reference = {"file": str(INTERNAL_REFERENCE.relative_to(REPO)),
                     "internal_only": True,
                     "license_note": "JFK 语音的公开再分发许可仍未核验，仅本机内部对照，不是公开素材",
                     "measurements": measure(INTERNAL_REFERENCE.read_bytes())}

    verdict = {
        "format_and_delivery_ok": not [name for name in checks if not checks[name]],
        "original_is_noisy_synthetic": (
            original["band_energy_share"]["3000-8000_hz"] > 0.30
            and original["spectral_flatness"] > 0.01),
        "reason": (
            "original.wav 由 scripts/create_a045_samples.mjs 合成：0.4*noise()*breath 的呼吸噪声项 "
            "叠加在 4 次谐波上；实测 3000-8000 Hz 能量占比 "
            f"{original['band_energy_share']['3000-8000_hz']:.3f}、谱平坦度 "
            f"{original['spectral_flatness']:.4f}，因此听感是噪声状而非清晰人声。"),
        "replacement_applied": False,
        "replacement_blocked_by": "没有经许可审核的人声音频源；外部素材站本轮不可达，且下载需用户明确批准",
    }
    evidence = {
        "captured_utc": __import__("datetime").datetime.now(
            __import__("datetime").timezone.utc).isoformat(),
        "frontend": str(FRONTEND),
        "samples": str(SAMPLES),
        "preview": PREVIEW,
        "synthesis": provenance.get("synthesis"),
        "generator": "a045-frontend/scripts/create_a045_samples.mjs",
        "files": records,
        "internal_reference": reference,
        "checks": checks,
        "problems": [name for name, passed in checks.items() if not passed],
        "verdict": verdict,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"problems": evidence["problems"], "verdict": verdict,
                      "original": original,
                      "internal_reference": reference["measurements"] if reference else None},
                     ensure_ascii=False, indent=2))
    if evidence["problems"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()