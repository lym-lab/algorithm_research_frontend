import numpy as np
import pytest

from src.framelet_svd_audio_wm.embed import embed_audio
from src.framelet_svd_audio_wm.extract import extract_watermark
from src.framelet_svd_audio_wm.metrics import bit_error_rate


@pytest.mark.parametrize("frame_length", [128, 256, 512, 1024])
def test_embed_npz_metadata_and_non_blind_extraction(frame_length: int, tmp_path) -> None:
    rng = np.random.default_rng(100 + frame_length)
    audio = rng.normal(scale=0.2, size=frame_length * 4)
    watermark_bits = np.asarray([1, 0, 1, 1, 0, 0, 1, 0, 0, 1, 1, 0], dtype=np.uint8)
    metadata_path = tmp_path / f"metadata-{frame_length}.npz"

    watermarked = embed_audio(
        audio,
        watermark_bits,
        alpha=0.05,
        metadata_path=metadata_path,
        frame_length=frame_length,
    )
    extracted = extract_watermark(watermarked, metadata_path=metadata_path, epsilon=0.025)

    assert watermarked.shape == audio.shape
    np.testing.assert_array_equal(extracted, watermark_bits)
    assert bit_error_rate(watermark_bits, extracted) == 0.0

    with np.load(metadata_path, allow_pickle=False) as metadata:
        expected_frames = audio.size // frame_length
        assert metadata["u1"].shape == (expected_frames, 4, 4)
        assert metadata["v1"].shape == (expected_frames, 4, 4)
        assert metadata["watermark_indices"].shape == (expected_frames, 12)
        assert int(metadata["level"]) == int(np.log2(frame_length // 16))


def test_extraction_uses_epsilon_with_greater_than_or_equal_boundary(tmp_path, monkeypatch) -> None:
    frame_length = 256
    metadata_path = tmp_path / "decision.npz"
    left = np.asarray(
        [[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]],
        dtype=np.float64,
    ) / 2.0
    singular_values = np.ones(4, dtype=np.float64)
    np.savez_compressed(
        metadata_path,
        format_version=np.asarray(1),
        u1=left[None, ...],
        v1=np.eye(4)[None, ...],
        watermark_indices=np.arange(12, dtype=np.int64)[None, ...],
        watermark_length=np.asarray(12),
        frame_count=np.asarray(1),
        frame_length=np.asarray(frame_length),
        level=np.asarray(4),
        alpha=np.asarray(0.05),
        original_length=np.asarray(frame_length),
    )
    monkeypatch.setattr(
        "src.framelet_svd_audio_wm.extract.np.linalg.svd",
        lambda matrix, full_matrices=True: (np.eye(4), singular_values, np.eye(4)),
    )

    recovered = extract_watermark(
        np.zeros(frame_length),
        metadata_path=metadata_path,
        epsilon=0.5,
        framelet_analysis=lambda frame, level: np.zeros(16),
    )

    np.testing.assert_array_equal(recovered, [1, 1, 1, 1, 1, 0, 1, 1, 0, 1, 0, 0])


def test_paper_extraction_uses_frame_threshold_and_votes_including_ties(tmp_path, monkeypatch) -> None:
    frame_length = 128
    metadata_path = tmp_path / "paper.npz"
    positions = [(i, j) for i in range(4) for j in range(4) if i != j]
    matrices = np.zeros((3, 4, 4))
    for matrix in matrices:
        matrix[positions[0]] = 0.2
    indices = np.arange(36).reshape(3, 12) % 20
    np.savez_compressed(
        metadata_path,
        format_version=1,
        u1=matrices,
        v1=np.broadcast_to(np.eye(4), (3, 4, 4)),
        watermark_indices=indices,
        watermark_length=20,
        frame_count=3,
        frame_length=frame_length,
        level=3,
        alpha=0.05,
        original_length=frame_length * 3,
    )
    monkeypatch.setattr(
        "src.framelet_svd_audio_wm.extract.np.linalg.svd",
        lambda matrix, full_matrices=True: (np.eye(4), np.ones(4), np.eye(4)),
    )

    recovered = extract_watermark(
        np.zeros(frame_length * 3),
        metadata_path=metadata_path,
        extraction_mode="paper",
        framelet_analysis=lambda frame, level: np.zeros(16),
    )
    np.testing.assert_array_equal(
        recovered, [1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0]
    )
    with pytest.raises(ValueError, match="per-frame threshold"):
        extract_watermark(
            np.zeros(frame_length * 3), metadata_path=metadata_path,
            extraction_mode="paper", epsilon=0.025,
        )
    with np.load(metadata_path, allow_pickle=False) as archive:
        metadata = {key: archive[key] for key in archive.files}
    metadata["u1"] = np.zeros_like(matrices)
    np.savez_compressed(metadata_path, **metadata)
    equal_observations = extract_watermark(
        np.zeros(frame_length * 3), metadata_path=metadata_path, extraction_mode="paper",
        framelet_analysis=lambda frame, level: np.zeros(16),
    )
    np.testing.assert_array_equal(equal_observations, np.ones(20, dtype=np.uint8))


def test_paper_extraction_round_trip_with_partial_payload_repetition(tmp_path) -> None:
    rng = np.random.default_rng(2026)
    bits = rng.integers(0, 2, size=20, dtype=np.uint8)
    audio = rng.normal(scale=0.15, size=128 * 7)
    metadata_path = tmp_path / "partial.npz"
    marked = embed_audio(audio, bits, alpha=0.05, metadata_path=metadata_path, frame_length=128)
    recovered = extract_watermark(marked, metadata_path=metadata_path, extraction_mode="paper")
    np.testing.assert_array_equal(recovered, bits)


def test_paper_majority_decides_after_frame_thresholds(tmp_path, monkeypatch) -> None:
    matrices = np.zeros((3, 4, 4))
    matrices[0, 0, 1] = 100.0
    matrices[1:, 0, 2] = 1.0
    path = tmp_path / "majority.npz"
    np.savez_compressed(
        path, format_version=1, u1=matrices, v1=np.broadcast_to(np.eye(4), (3, 4, 4)),
        watermark_indices=np.tile(np.arange(12), (3, 1)), watermark_length=12,
        frame_count=3, frame_length=128, level=3, alpha=0.05, original_length=384,
    )
    monkeypatch.setattr(
        "src.framelet_svd_audio_wm.extract.np.linalg.svd",
        lambda matrix, full_matrices=True: (np.eye(4), np.ones(4), np.eye(4)),
    )
    recovered = extract_watermark(
        np.zeros(384), metadata_path=path, extraction_mode="paper",
        framelet_analysis=lambda frame, level: np.zeros(16),
    )
    np.testing.assert_array_equal(recovered, [0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
