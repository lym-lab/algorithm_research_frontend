from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from n019.wnt_attack import (
    AngularMarginHead,
    WntClassifier,
    crop_or_tile,
    exclude_speakers,
    freeze_wavlm_trunk,
    load_kaldi_rows,
    read_speaker_set,
    resolve_audio,
    resume_epoch_from_checkpoint,
    resume_batch_in_epoch_from_checkpoint,
)


class WntAttackTests(unittest.TestCase):
    def test_crop_tiles_short_audio_to_exact_length(self) -> None:
        waveform = torch.tensor([1.0, 2.0, 3.0])
        cropped = crop_or_tile(waveform, samples=8, start=0)
        self.assertEqual(cropped.numel(), 8)
        self.assertEqual(cropped[0].item(), 1.0)

    def test_kaldi_loader_requires_materialised_audio(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "wav.scp").write_text(
                "utt-a flac -d -c a.flac |\n",
                encoding="utf-8",
            )
            (root / "utt2spk").write_text("utt-a speaker-a\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "materialised WAVs"):
                load_kaldi_rows(root)

    def test_resolve_audio_rejects_pipe(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError, "materialised WAVs"):
                resolve_audio(Path(temporary), "cat a.wav |")

    def test_aam_margin_changes_target_logit(self) -> None:
        head = AngularMarginHead(
            4,
            3,
            margin=0.5,
            scale=1.0,
        )
        with torch.no_grad():
            head.weight.copy_(
                torch.tensor(
                    [
                        [1.0, 0.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0, 0.0],
                        [0.0, 0.0, 1.0, 0.0],
                    ]
                )
            )
        embeddings = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        logits = head(embeddings, torch.tensor([0]))
        self.assertLess(float(logits[0, 0].detach()), 1.0)

    def test_aam_head_keeps_finite_gradients_under_bf16_autocast(self) -> None:
        head = AngularMarginHead(
            4,
            3,
            margin=0.2,
            scale=30.0,
        )
        with torch.no_grad():
            head.weight.copy_(torch.eye(4)[:3])
        embeddings = torch.tensor(
            [[1.0, 0.0, 0.0, 0.0]],
            dtype=torch.bfloat16,
            requires_grad=True,
        )
        labels = torch.tensor([0])
        with torch.autocast("cpu", dtype=torch.bfloat16):
            logits = head(embeddings, labels)
        loss = torch.nn.functional.cross_entropy(logits.float(), labels)
        loss.backward()
        self.assertTrue(torch.isfinite(logits).all())
        self.assertTrue(torch.isfinite(embeddings.grad).all())
        self.assertTrue(torch.isfinite(head.weight.grad).all())

    def test_classifier_joins_encoder_and_aam_head(self) -> None:
        class DummyEncoder(torch.nn.Module):
            def forward(self, waveforms: torch.Tensor) -> torch.Tensor:
                return torch.nn.functional.normalize(
                    waveforms[:, :4],
                    dim=1,
                )

        head = AngularMarginHead(4, 2, margin=0.0, scale=30.0)
        classifier = WntClassifier(DummyEncoder(), head)
        logits = classifier(
            torch.tensor([[1.0, 0.0, 0.0, 0.0, 9.0]]),
            torch.tensor([0]),
        )
        self.assertEqual(tuple(logits.shape), (1, 2))

    def test_freeze_wavlm_keeps_top_layers_trainable(self) -> None:
        class DummyModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.wavlm = torch.nn.Linear(3, 4)
                self.top_layers = torch.nn.Linear(4, 2)

        model = DummyModel()
        frozen, trainable = freeze_wavlm_trunk(model)

        self.assertEqual(frozen, 16)
        self.assertEqual(trainable, 10)
        self.assertFalse(any(p.requires_grad for p in model.wavlm.parameters()))
        self.assertTrue(
            all(p.requires_grad for p in model.top_layers.parameters())
        )

    def test_resume_repeats_an_incomplete_epoch(self) -> None:
        self.assertEqual(
            resume_epoch_from_checkpoint(
                {"epoch": 2, "epoch_completed": False},
                epochs=4,
            ),
            2,
        )

    def test_resume_advances_after_a_completed_epoch(self) -> None:
        self.assertEqual(
            resume_epoch_from_checkpoint(
                {"epoch": 2, "epoch_completed": True},
                epochs=4,
            ),
            3,
        )

    def test_resume_defaults_legacy_checkpoint_to_incomplete_epoch(self) -> None:
        self.assertEqual(
            resume_epoch_from_checkpoint({"epoch": 1}, epochs=4),
            1,
        )

    def test_resume_skips_completed_batches_from_incomplete_epoch(self) -> None:
        self.assertEqual(
            resume_batch_in_epoch_from_checkpoint(
                {
                    "epoch": 7,
                    "epoch_completed": False,
                    "batch_in_epoch": 4000,
                }
            ),
            4000,
        )

    def test_resume_batch_offset_is_zero_for_completed_epoch(self) -> None:
        self.assertEqual(
            resume_batch_in_epoch_from_checkpoint(
                {
                    "epoch": 7,
                    "epoch_completed": True,
                    "batch_in_epoch": 4000,
                }
            ),
            0,
        )

    def test_resume_defaults_legacy_checkpoint_to_zero_batch_offset(self) -> None:
        self.assertEqual(
            resume_batch_in_epoch_from_checkpoint(
                {"epoch": 7, "epoch_completed": False}
            ),
            0,
        )

    def test_holdout_speaker_filter_reindexes_remaining_speakers(self) -> None:
        rows = [
            {
                "id": "utt-a",
                "speaker": "speaker-a",
                "speaker_index": 0,
                "audio": "/tmp/a.wav",
            },
            {
                "id": "utt-b",
                "speaker": "speaker-b",
                "speaker_index": 1,
                "audio": "/tmp/b.wav",
            },
        ]
        filtered, speakers = exclude_speakers(rows, {"speaker-a"})

        self.assertEqual(speakers, ["speaker-b"])
        self.assertEqual(len(filtered), 1)
        self.assertEqual(filtered[0]["speaker_index"], 0)

    def test_speaker_set_accepts_json_list(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "holdout.json"
            path.write_text('["speaker-a", "speaker-b"]', encoding="utf-8")
            self.assertEqual(
                read_speaker_set(path),
                {"speaker-a", "speaker-b"},
            )


if __name__ == "__main__":
    unittest.main()
