"""Data contracts and adapters for precomputed DiffAnon features.

The paper's SpeechTokenizer, MPM and FreeVC components are not released as a
single public pipeline.  This module makes those boundaries explicit and
supports a simple ``.npz`` interchange format for exact feature caching.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import torch
from torch.utils.data import Dataset


def manifest_path(manifest: Path, value: str) -> Path:
    """Accept absolute paths, manifest-relative paths, and legacy cwd paths."""
    path = Path(value)
    if path.is_absolute():
        return path
    relative = manifest.parent / path
    return relative if relative.exists() or not path.exists() else path


@dataclass
class FeatureBundle:
    """One utterance of cached features.

    Shapes: ``target`` and ``semantic`` are ``[frames, 1024]``;
    ``prosody`` is ``[frames, 256]`` and ``speaker`` is ``[256]``.
    """

    target: np.ndarray
    semantic: np.ndarray
    prosody: np.ndarray
    speaker: np.ndarray
    key: str = ""
    rhythm: np.ndarray | None = None
    phone_ids: np.ndarray | None = None
    word_position: np.ndarray | None = None
    word_boundary: np.ndarray | None = None
    ssl: np.ndarray | None = None
    ssl_model_id: str = ""
    phone_vocab_id: str = ""
    leakage_id: str = ""
    dialogue_context: np.ndarray | None = None
    dialogue_context_id: str = ""

    def validate(self, embedding_dim: int | None = 1024, prosody_dim: int | None = 256,
                 speaker_dim: int | None = 256) -> None:
        if self.target.ndim != 2 or (embedding_dim is not None and self.target.shape[1] != embedding_dim):
            expected = "any" if embedding_dim is None else str(embedding_dim)
            raise ValueError(f"target must be [frames,{expected}]")
        if self.semantic.shape != self.target.shape:
            raise ValueError("semantic must have exactly target's shape")
        if self.prosody.ndim != 2 or self.prosody.shape[0] != self.target.shape[0] or (
            prosody_dim is not None and self.prosody.shape[1] != prosody_dim
        ):
            expected = "any" if prosody_dim is None else str(prosody_dim)
            raise ValueError(f"prosody must be [frames,{expected}]")
        if self.speaker.ndim == 1:
            speaker_width = self.speaker.shape[0]
        elif self.speaker.ndim == 2 and self.speaker.shape[0] == 1:
            speaker_width = self.speaker.shape[1]
        else:
            speaker_width = -1
        if speaker_width < 0 or (speaker_dim is not None and speaker_width != speaker_dim):
            expected = "any" if speaker_dim is None else str(speaker_dim)
            raise ValueError(f"speaker must be [{expected}]")
        frames = self.target.shape[0]
        for name in ("phone_ids", "word_position", "word_boundary"):
            value = getattr(self, name)
            if value is not None and value.shape != (frames,):
                raise ValueError(f"{name} must be [frames]")
        if self.rhythm is not None and (self.rhythm.ndim != 2 or self.rhythm.shape[0] != frames):
            raise ValueError("rhythm must be [frames,dim]")
        if self.ssl is not None and (self.ssl.ndim != 2 or self.ssl.shape[0] != frames):
            raise ValueError("ssl must be [frames,dim]")
        if self.dialogue_context is not None and (
                self.dialogue_context.ndim != 2 or self.dialogue_context.shape[0] != frames):
            raise ValueError("dialogue_context must be [frames,dim]")
        if self.dialogue_context is not None and not self.dialogue_context_id:
            raise ValueError("dialogue_context requires a non-empty dialogue_context_id")
        if self.dialogue_context is None and self.dialogue_context_id:
            raise ValueError("dialogue_context_id was provided without dialogue_context")


def load_npz(path: str | Path, embedding_dim: int | None = 1024,
             prosody_dim: int | None = 256, speaker_dim: int | None = 256) -> FeatureBundle:
    p = Path(path)
    with np.load(p, allow_pickle=False) as z:
        missing = [k for k in ("target", "semantic", "prosody", "speaker") if k not in z]
        if missing:
            raise KeyError(f"{p} is missing keys: {', '.join(missing)}")
        item = FeatureBundle(
            *(z[k].astype(np.float32) for k in ("target", "semantic", "prosody", "speaker")),
            key=p.stem,
            rhythm=z["rhythm"].astype(np.float32) if "rhythm" in z else None,
            phone_ids=z["phone_ids"].astype(np.int64) if "phone_ids" in z else None,
            word_position=z["word_position"].astype(np.float32) if "word_position" in z else None,
            word_boundary=z["word_boundary"].astype(np.float32) if "word_boundary" in z else None,
            ssl=z["ssl"].astype(np.float32) if "ssl" in z else None,
            ssl_model_id=str(z["ssl_model_id"].item()) if "ssl_model_id" in z else "",
            phone_vocab_id=str(z["phone_vocab_id"].item()) if "phone_vocab_id" in z else "",
            leakage_id=str(z["leakage_id"].item()) if "leakage_id" in z else "",
            dialogue_context=(z["dialogue_context"].astype(np.float32)
                              if "dialogue_context" in z else None),
            dialogue_context_id=(str(z["dialogue_context_id"].item())
                                 if "dialogue_context_id" in z else ""),
        )
    item.validate(embedding_dim, prosody_dim, speaker_dim)
    return item


def save_npz(path: str | Path, item: FeatureBundle) -> None:
    item.validate(embedding_dim=None, prosody_dim=None, speaker_dim=None)
    arrays = {name: getattr(item, name) for name in
              ("target", "semantic", "prosody", "speaker", "rhythm", "phone_ids",
               "word_position", "word_boundary", "ssl", "dialogue_context")
              if getattr(item, name) is not None}
    if item.ssl_model_id:
        arrays["ssl_model_id"] = np.asarray(item.ssl_model_id)
    if item.phone_vocab_id:
        arrays["phone_vocab_id"] = np.asarray(item.phone_vocab_id)
    if item.leakage_id:
        arrays["leakage_id"] = np.asarray(item.leakage_id)
    if item.dialogue_context_id:
        arrays["dialogue_context_id"] = np.asarray(item.dialogue_context_id)
    np.savez_compressed(path, **arrays)


class NPZFeatureDataset(Dataset):
    """Dataset over files written by :func:`save_npz`."""

    def __init__(self, root: str | Path, embedding_dim: int | None = 1024,
                 prosody_dim: int | None = 256, speaker_dim: int | None = 256):
        root = Path(root)
        self.files = sorted(root.glob("*.npz"))
        if not self.files:
            raise FileNotFoundError(f"no .npz feature files under {root}")
        self.dims = (embedding_dim, prosody_dim, speaker_dim)
        with np.load(self.files[0], allow_pickle=False) as z:
            self.optional_keys = tuple(key for key in
                                       ("rhythm", "phone_ids", "word_position",
                                        "word_boundary", "ssl", "dialogue_context") if key in z)
            self.ssl_model_id = str(z["ssl_model_id"].item()) if "ssl_model_id" in z else ""
            self.phone_vocab_id = str(z["phone_vocab_id"].item()) if "phone_vocab_id" in z else ""
            self.leakage_id = str(z["leakage_id"].item()) if "leakage_id" in z else ""
            self.dialogue_context_id = (str(z["dialogue_context_id"].item())
                                        if "dialogue_context_id" in z else "")
            self.optional_shapes = {key: z[key].shape[1:] for key in self.optional_keys}
        self.max_phone_id = 0
        for path in self.files:
            with np.load(path, allow_pickle=False) as z:
                present = tuple(key for key in ("rhythm", "phone_ids", "word_position",
                                                "word_boundary", "ssl", "dialogue_context") if key in z)
                if present != self.optional_keys:
                    raise ValueError(f"inconsistent optional conditions in {path}: {present} vs {self.optional_keys}")
                for key in self.optional_keys:
                    if z[key].shape[1:] != self.optional_shapes[key]:
                        raise ValueError(f"inconsistent {key} dimensions in {path}")
                model_id = str(z["ssl_model_id"].item()) if "ssl_model_id" in z else ""
                if model_id != self.ssl_model_id:
                    raise ValueError(f"inconsistent SSL model identity in {path}")
                vocab_id = str(z["phone_vocab_id"].item()) if "phone_vocab_id" in z else ""
                if vocab_id != self.phone_vocab_id:
                    raise ValueError(f"inconsistent phone vocabulary identity in {path}")
                leakage_id = str(z["leakage_id"].item()) if "leakage_id" in z else ""
                if leakage_id != self.leakage_id:
                    raise ValueError(f"inconsistent leakage-gate identity in {path}")
                context_id = (str(z["dialogue_context_id"].item())
                              if "dialogue_context_id" in z else "")
                if context_id != self.dialogue_context_id:
                    raise ValueError(f"inconsistent dialogue-context identity in {path}")
                if "phone_ids" in z and z["phone_ids"].size:
                    self.max_phone_id = max(self.max_phone_id, int(z["phone_ids"].max()))

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        x = load_npz(self.files[index], *self.dims)
        result = {
            "target": torch.from_numpy(x.target),
            "semantic": torch.from_numpy(x.semantic),
            "prosody": torch.from_numpy(x.prosody),
            "speaker": torch.from_numpy(x.speaker),
            "key": x.key,
        }
        for name in self.optional_keys:
            value = getattr(x, name)
            assert value is not None
            dtype = torch.long if name == "phone_ids" else torch.float32
            result[name] = torch.from_numpy(value).to(dtype=dtype)
        return result


def collate_fixed(batch: Iterable[dict[str, torch.Tensor | str]]) -> dict[str, torch.Tensor | list[str]]:
    """Collate only fixed-length examples; variable-length bucketing is left to the caller."""
    batch = list(batch)
    frames = {int(item["target"].shape[0]) for item in batch}  # type: ignore[index]
    if len(frames) != 1:
        raise ValueError("collate_fixed requires equal frame lengths; pre-crop or bucket utterances")
    out: dict[str, torch.Tensor | list[str]] = {}
    keys = ("target", "semantic", "prosody", "speaker", "rhythm", "phone_ids",
            "word_position", "word_boundary", "ssl", "dialogue_context")
    for key in keys:
        if any(key in item for item in batch):
            if not all(key in item for item in batch):
                raise ValueError(f"mixed presence of optional feature {key!r} in batch")
            out[key] = torch.stack([item[key] for item in batch])  # type: ignore[arg-type]
    out["key"] = [str(item["key"]) for item in batch]
    return out


def collate_crop(batch: Iterable[dict[str, torch.Tensor | str]], frames: int,
                 random_crop: bool = True) -> dict[str, torch.Tensor | list[str]]:
    """Pad or crop variable-length utterances to a training window.

    ``frame_mask`` marks real (unpadded) positions.  Keeping this mask in the
    batch prevents short utterances from contributing artificial zero targets
    to the diffusion objective.
    """
    batch = list(batch)
    if frames <= 0:
        raise ValueError("frames must be positive")
    keys = [str(item["key"]) for item in batch]
    out: dict[str, torch.Tensor | list[str]] = {"key": keys}
    # Sample one crop per utterance and reuse it for target and every
    # condition. Independent starts would silently misalign the training pair.
    starts: list[int] = []
    masks: list[torch.Tensor] = []
    for item in batch:
        target = item["target"]
        assert isinstance(target, torch.Tensor)
        length = target.shape[0]
        if length > frames:
            starts.append(int(torch.randint(0, length - frames + 1, ()).item()) if random_crop else 0)
            masks.append(torch.ones(frames, dtype=torch.bool))
        else:
            starts.append(0)
            valid = torch.zeros(frames, dtype=torch.bool)
            valid[:length] = True
            masks.append(valid)
    keys = ("target", "semantic", "prosody", "speaker", "rhythm", "phone_ids",
            "word_position", "word_boundary", "ssl", "dialogue_context")
    for key in keys:
        if not any(key in item for item in batch):
            continue
        if not all(key in item for item in batch):
            raise ValueError(f"mixed presence of optional feature {key!r} in batch")
        chunks = []
        for index, item in enumerate(batch):
            x = item[key]  # type: ignore[assignment]
            if key == "speaker":
                chunks.append(x)
                continue
            assert isinstance(x, torch.Tensor)
            length = x.shape[0]
            if length > frames:
                start = starts[index]
                x = x[start:start + frames]
            elif length < frames:
                if x.ndim == 1:
                    x = torch.nn.functional.pad(x, (0, frames - length))
                else:
                    x = torch.nn.functional.pad(x, (0, 0, 0, frames - length))
            chunks.append(x)
        out[key] = torch.stack(chunks)  # type: ignore[arg-type]
    out["frame_mask"] = torch.stack(masks)
    return out
