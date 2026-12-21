"""CPU inference adapter for the frozen KeyBound handoff model."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
import hashlib
import os
import sys

import soundfile as sf
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = Path(os.environ.get("KEYBOUND_MODEL_DIR", ROOT / "deployment" / "model")).resolve()
sys.path.insert(0, str(MODEL_DIR))
from train_smoke import Watermarker, pcm16  # noqa: E402

RATE = 16000
MAX_SECONDS = 120
THRESHOLD = 0.19626614451408386
EXPECTED_SHA256 = "3202b06bd8306dc3d9edeb3c904ad78f724f9421a036cd0784878a3bf0d94d96"


def require_bits(value: str, label: str) -> torch.Tensor:
    if not isinstance(value, str) or len(value) != 16 or set(value) - {"0", "1"}:
        raise ValueError(f"{label}必须是恰好 16 位的二进制字符串")
    return torch.tensor([digit == "1" for digit in value], dtype=torch.bool)


def read_wav(data: bytes) -> torch.Tensor:
    if not data.startswith(b"RIFF") or data[8:12] != b"WAVE":
        raise ValueError("请上传 WAV 文件，或使用页面录音功能")
    try:
        stream = BytesIO(data)
        info = sf.info(stream)
        if info.samplerate != RATE or info.channels != 1 or info.subtype != "PCM_16":
            raise ValueError("仅支持 16 kHz、单声道、16 位 PCM WAV")
        if not RATE <= info.frames <= MAX_SECONDS * RATE:
            raise ValueError("音频长度须为 1–120 秒")
        stream.seek(0)
        samples, rate = sf.read(stream, dtype="int16")
    except (RuntimeError, sf.LibsndfileError) as exc:
        raise ValueError("WAV 文件无法读取") from exc
    if rate != RATE or samples.shape != (info.frames,):
        raise ValueError("WAV 文件数据不完整")
    return torch.from_numpy(samples.copy()).float() / 32767


def write_wav(samples: torch.Tensor) -> bytes:
    out = BytesIO()
    sf.write(out, pcm16(samples).numpy(), RATE, format="WAV", subtype="PCM_16")
    return out.getvalue()


class Engine:
    def __init__(self) -> None:
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        weights = MODEL_DIR / "keybound.pt"
        if hashlib.sha256(weights.read_bytes()).hexdigest() != EXPECTED_SHA256:
            raise RuntimeError("模型权重 SHA-256 不匹配")
        self.model = Watermarker(architecture="seanet", learned_strength=True, host_bound=True).eval()
        self.model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)

    @torch.inference_mode()
    def embed(self, data: bytes, message: str, secret: str) -> bytes:
        payload, key = require_bits(message, "消息"), require_bits(secret, "密钥")
        samples = read_wav(data)
        frames = F.pad(samples, (0, (-len(samples)) % RATE)).view(-1, RATE)
        marked = []
        for group in frames.split(8):
            marked.append(self.model.embed(group, payload.expand(len(group), -1), key.expand(len(group), -1), None))
        return write_wav(torch.cat(marked).flatten()[: len(samples)])

    @torch.inference_mode()
    def verify(self, data: bytes, message: str, secret: str) -> dict:
        payload, key = require_bits(message, "消息"), require_bits(secret, "密钥")
        samples = read_wav(data)
        frames = samples.unfold(0, RATE, RATE // 2)
        offsets = list(range(0, len(samples) - RATE + 1, RATE // 2))
        if offsets[-1] + RATE < len(samples):
            frames = torch.cat((frames, samples[-RATE:].unsqueeze(0)))
        scores, logits = zip(*(self.model.detect(group.contiguous()) for group in frames.split(8)))
        scores, logits = torch.cat(scores), torch.cat(logits)
        present = scores >= THRESHOLD
        decoded = logits.gt(0) ^ key
        matches = (decoded == payload).sum(1)
        passed = present & (matches >= 14)
        vote_bits = None
        vote_matches = None
        if present.any():
            weights = scores[present, None]
            recovered = ((logits[present].gt(0).float() * weights).sum(0) > weights.sum() / 2) ^ key
            vote_bits = "".join(str(int(bit)) for bit in recovered.tolist())
            vote_matches = int((recovered == payload).sum())
        return {
            "timeline": [
                {"start_sample": start, "end_sample": start+RATE,
                 "score": float(score), "present": bool(hit),
                 "matches": int(bits), "verified": bool(ok)}
                for start,score,hit,bits,ok in zip(offsets,scores,present,matches,passed)
            ],
            "duration_seconds": round(len(samples) / RATE, 3),
            "threshold": THRESHOLD,
            "windows": len(frames),
            "presence_max": round(float(scores.max()), 6),
            "present_windows": int(present.sum()),
            "verified_windows": int(passed.sum()),
            "source_verified": bool(passed.any()),
            "voted_message": vote_bits,
            "voted_match_bits": vote_matches,
            "best_window_match_bits": int(matches[present].max()) if present.any() else None,
        }
