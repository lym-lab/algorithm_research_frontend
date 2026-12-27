from pathlib import Path

import torch

from n019.eval_wnt import cached_embed_file, resolve_audio


class _DummyEmbedder:
    kind = "nt"
    dimension = 3

    def __init__(self, model_path: Path) -> None:
        self.model_path = model_path
        self.calls = 0

    def embed_file(self, path: Path) -> torch.Tensor:
        self.calls += 1
        return torch.tensor([1.0, 2.0, 3.0])


def test_cached_embed_file_reuses_exact_cache(tmp_path: Path) -> None:
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"not-decoded-by-the-dummy")
    model = tmp_path / "model"
    model.mkdir()
    embedder = _DummyEmbedder(model)

    first = cached_embed_file(embedder, audio, tmp_path / "cache")
    second = cached_embed_file(embedder, audio, tmp_path / "cache")

    assert embedder.calls == 1
    assert torch.equal(first, second)


def test_resolve_audio_accepts_vendor_relative_data_prefix(
    tmp_path: Path,
) -> None:
    vpc_root = tmp_path / "vpc" / "data"
    audio = vpc_root / "libri_test" / "wav" / "speaker-1.wav"
    audio.parent.mkdir(parents=True)
    audio.write_bytes(b"audio")
    enroll_dir = vpc_root / "libri_test_enrolls"
    enroll_dir.mkdir()

    resolved = resolve_audio(
        enroll_dir,
        "data/libri_test/wav/speaker-1.wav",
        vpc_data_root=vpc_root,
    )

    assert resolved == audio.resolve()
