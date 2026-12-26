"""Frozen WavMark inference with the registered checkpoint."""

import numpy as np
import torch

from .audio import SAMPLE_RATE
from .manifest import file_sha256

PATTERN = np.array([1, 1, 1, 1, 0, 0, 1, 0, 0, 1, 1, 1, 0, 1, 1, 0], dtype=np.float32)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return torch.device(name)


def freeze(model):
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


class FrozenWavMark:
    name = "wavmark"

    def __init__(self, device="cpu", checkpoint=None):
        import wavmark
        from wavmark.utils.wm_add_util import fix_pattern

        self.api = wavmark
        self.device = resolve_device(str(device))
        self.checkpoint_sha256 = file_sha256(checkpoint)
        self.model = freeze(wavmark.load_model(checkpoint).to(self.device))
        if not np.array_equal(np.array(fix_pattern[:16]), PATTERN):
            raise RuntimeError("installed WavMark uses an unexpected synchronization pattern")

    def provenance(self):
        return {"backend": self.name, "checkpoint_sha256": self.checkpoint_sha256,
                "embedding": "1-second aligned low-level encode, single pass"}

    @torch.inference_mode()
    def embed(self, audio: np.ndarray, messages: np.ndarray, slot_seconds=2) -> np.ndarray:
        chunks = np.asarray(audio, dtype=np.float32).reshape(-1, SAMPLE_RATE)
        payload = np.stack([messages[(i // slot_seconds) % len(messages)] for i in range(len(chunks))])
        words = np.concatenate([np.tile(PATTERN, (len(chunks), 1)), payload], axis=1)
        signal = torch.from_numpy(chunks).to(self.device)
        words = torch.as_tensor(words, dtype=torch.float32, device=self.device)
        encoded = self.model.encode(signal, words)
        if encoded.shape != signal.shape or not torch.isfinite(encoded).all():
            raise RuntimeError("WavMark embedding produced invalid shape/values")
        return encoded.cpu().numpy().reshape(-1).copy()

    @torch.inference_mode()
    def soft_read(self, audio: np.ndarray) -> np.ndarray:
        chunks = np.asarray(audio, dtype=np.float32).reshape(-1, SAMPLE_RATE)
        scores = self.model.decode(torch.from_numpy(chunks).to(self.device))
        if scores.shape != (len(chunks), 32) or not torch.isfinite(scores).all():
            raise RuntimeError("WavMark must return one finite 32-score vector per 1-second chunk")
        return scores.cpu().numpy().copy()

    def native_decode(self, audio: np.ndarray, messages=1, slot_seconds=2):
        """Released sliding-window decoder, applied independently to known A/B slots."""
        outputs = []
        for parity in range(messages):
            if messages == 1:
                regions = [audio]
            else:
                width = slot_seconds * SAMPLE_RATE
                regions = [audio[i:i + width] for i in range(0, len(audio), width)
                           if (i // width) % messages == parity]
            votes = []
            for region in regions:
                decoded, info = self.api.decode_watermark(self.model, region, show_progress=False)
                if decoded is not None:
                    # Released decoder votes on hard bits from accepted windows, not per-slot votes.
                    votes.extend(np.asarray(item["msg"])[16:] for item in info["results"])
            outputs.append(np.mean(votes, axis=0) >= 0.5 if votes else np.full(16, -1))
        return np.asarray(outputs, dtype=np.int64)


def make_watermarker(config):
    return FrozenWavMark(config.device, config.checkpoint)


def grid_baseline(scores: np.ndarray, messages=1, slot_seconds=2):
    """Pattern-gated fixed-grid baseline; reject unmatched chunks, keep failures explicit."""
    matches = ((scores[:, :16] >= 0.5) == PATTERN).all(axis=1)
    predictions = np.full((messages, 16), -1, dtype=np.int64)
    parity = (np.arange(len(scores)) // slot_seconds) % messages
    for index in range(messages):
        selected = matches & (parity == index)
        if selected.any():
            predictions[index] = (scores[selected, 16:] >= 0.5).mean(axis=0) >= 0.5
    presence = float(np.max(((PATTERN * 2 - 1) * (scores[:, :16] - 0.5)).mean(axis=1)))
    return predictions, presence
