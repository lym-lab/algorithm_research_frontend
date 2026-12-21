from __future__ import annotations

import random
import tempfile
import unittest
from pathlib import Path

import torch

from discretewm_lite.checkpoint import (
    load_training_state,
    restore_random_states,
    save_training_state,
)
from discretewm_lite.audio import write_pcm16_mono
from discretewm_lite.config import ModelConfig
from discretewm_lite.data import SpeechManifestDataset
from discretewm_lite.losses import MultiResolutionSTFTLoss
from discretewm_lite.models.blocks import random_frame_mask
from discretewm_lite.models.model import DiscreteWMLite
from discretewm_lite.selection import manipulate_tokens, select_fixed_frames
from discretewm_lite.train_stage1 import (
    differentiable_token_cycle,
    evaluate as evaluate_stage1,
    parity_restoration_loss,
    random_opposite_parity_tokens,
)


def tiny_config() -> ModelConfig:
    return ModelConfig(
        hidden_dim=16, codebook_dim=8, num_codes=8, num_res_blocks=1,
        transformer_layers=1, transformer_heads=4, transformer_ff_dim=32,
    )


class CoreModelTest(unittest.TestCase):
    def test_stft_round_trip(self):
        model = DiscreteWMLite(tiny_config())
        waveform = torch.randn(2, 24_000) * 0.1
        magnitude, phase = model.stft(waveform)
        restored = model.stft.inverse(magnitude, phase, waveform.shape[-1])
        self.assertEqual(restored.shape, waveform.shape)
        self.assertLess((restored - waveform).abs().max().item(), 2e-5)

    def test_forward_shapes_and_gradients(self):
        model = DiscreteWMLite(tiny_config())
        waveform = torch.randn(2, 4_000, requires_grad=True)
        frames = model.stft(waveform)[0].shape[1]
        mask = random_frame_mask(2, frames, 0.25, waveform.device)
        output = model(waveform, mask)
        self.assertEqual(output["indices"].shape, (2, frames))
        self.assertEqual(output["localizer_logits"].shape, (2, frames))
        loss = (
            output["reconstructed"][mask].square().mean()
            + output["codebook_loss"] + output["commitment_loss"]
            + output["localizer_logits"].square().mean()
            + output["restorer_logits"].square().mean()
        )
        loss.backward()
        self.assertIsNotNone(model.encoder.backbone.input_projection.weight.grad)

    def test_reconstruction_gradient_reaches_encoder_through_vq(self):
        model = DiscreteWMLite(tiny_config())
        waveform = torch.randn(1, 4_000)
        magnitude, _ = model.stft(waveform)
        encoded = model.encode(magnitude)
        token_ids = encoded["indices"]
        mask = torch.zeros_like(token_ids, dtype=torch.bool)
        mask[0, :3] = True
        reconstructed = model.decode_tokens(
            token_ids, magnitude, mask, encoded["quantized"]
        )
        reconstructed[mask].square().mean().backward()
        gradient = model.encoder.backbone.input_projection.weight.grad
        self.assertIsNotNone(gradient)
        self.assertGreater(gradient.abs().sum().item(), 0.0)

    def test_decoder_preserves_unmasked_frames(self):
        model = DiscreteWMLite(tiny_config())
        waveform = torch.randn(1, 4_000)
        magnitude, _ = model.stft(waveform)
        token_ids = model.encode(magnitude)["indices"]
        mask = torch.zeros_like(token_ids, dtype=torch.bool)
        mask[0, :3] = True
        reconstructed = model.decode_tokens(token_ids, magnitude, mask)
        self.assertTrue(torch.equal(reconstructed[~mask], magnitude[~mask]))

    def test_manipulator_forward_and_parity_constraint(self):
        model = DiscreteWMLite(tiny_config())
        token_ids = torch.tensor([[0, 1, 2, 3, 4, 5]])
        mask = torch.tensor([[False, True, False, True, False, False]])
        logits = model.manipulator(token_ids, mask)
        self.assertEqual(logits.shape, (1, 6, 8))
        for use_manipulator in (False, True):
            changed = manipulate_tokens(model, token_ids, [0, 2, 4], "101", use_manipulator)
            self.assertEqual((changed[0, [0, 2, 4]] % 2).tolist(), [1, 0, 1])
            self.assertTrue(torch.equal(changed[0, [1, 3, 5]], token_ids[0, [1, 3, 5]]))

    def test_training_manipulation_changes_only_masked_parity(self):
        model = DiscreteWMLite(tiny_config())
        token_ids = torch.tensor([[0, 1, 2, 3, 4, 5]])
        mask = torch.tensor([[True, True, False, True, False, False]])
        changed, flipped = random_opposite_parity_tokens(model, token_ids, mask, 1.0)
        self.assertTrue(torch.equal(flipped, mask))
        self.assertEqual((changed[mask] % 2).tolist(), [1, 0, 0])
        self.assertTrue(torch.equal(changed[~mask], token_ids[~mask]))
        unchanged, not_flipped = random_opposite_parity_tokens(
            model, token_ids, mask, 0.0
        )
        self.assertTrue(torch.equal(unchanged, token_ids))
        self.assertFalse(not_flipped.any())

    def test_token_cycle_loss_is_differentiable(self):
        model = DiscreteWMLite(tiny_config())
        reconstructed = torch.randn(1, 6, model.config.num_frequencies, requires_grad=True)
        token_ids = torch.tensor([[0, 1, 2, 3, 4, 5]])
        mask = torch.tensor([[True, True, False, True, False, False]])
        loss, accuracy = differentiable_token_cycle(
            model, reconstructed, token_ids, mask, temperature=1.0
        )
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(accuracy.shape, torch.Size([]))
        loss.backward()
        self.assertIsNotNone(reconstructed.grad)
        self.assertGreater(reconstructed.grad.abs().sum().item(), 0.0)
        self.assertIsNone(model.quantizer.embedding.weight.grad)
        with self.assertRaises(ValueError):
            differentiable_token_cycle(model, reconstructed, token_ids, mask, 0.0)

    def test_frozen_token_cycle_reaches_decoder_but_not_encoder(self):
        model = DiscreteWMLite(tiny_config())
        log_magnitude = torch.randn(1, 6, model.config.num_frequencies)
        token_ids = torch.tensor([[0, 1, 2, 3, 4, 5]])
        mask = torch.tensor([[True, True, False, True, False, False]])
        reconstructed = model.decode_tokens(token_ids, log_magnitude, mask)
        loss, _ = differentiable_token_cycle(
            model,
            reconstructed,
            token_ids,
            mask,
            temperature=1.0,
            freeze_encoder=True,
        )
        loss.backward()
        self.assertIsNone(model.encoder.backbone.input_projection.weight.grad)
        decoder_gradient = model.decoder.input_projection.weight.grad
        self.assertIsNotNone(decoder_gradient)
        self.assertGreater(decoder_gradient.abs().sum().item(), 0.0)
        self.assertTrue(model.encoder.backbone.input_projection.weight.requires_grad)

    def test_parity_token_cycle_matches_grouped_soft_vq_objective(self):
        model = DiscreteWMLite(tiny_config())
        reconstructed = torch.randn(1, 6, model.config.num_frequencies, requires_grad=True)
        token_ids = torch.tensor([[0, 1, 2, 3, 4, 5]])
        mask = torch.tensor([[True, True, False, True, False, False]])
        loss, accuracy = differentiable_token_cycle(
            model,
            reconstructed,
            token_ids,
            mask,
            temperature=1.0,
            freeze_encoder=True,
            objective="parity",
        )
        with torch.no_grad():
            features = model.encoder(reconstructed)[mask]
            candidates = model.quantizer.embedding.weight
            distances = (
                features.square().sum(dim=1, keepdim=True)
                - 2.0 * features @ candidates.t()
                + candidates.square().sum(dim=1).unsqueeze(0)
            )
            parity = torch.arange(model.config.num_codes) % 2
            even = torch.logsumexp(-distances[:, parity == 0], dim=1)
            odd = torch.logsumexp(-distances[:, parity == 1], dim=1)
            expected = torch.nn.functional.binary_cross_entropy_with_logits(
                odd - even, (token_ids[mask] % 2).float()
            )
        self.assertTrue(torch.allclose(loss, expected))
        self.assertEqual(accuracy.shape, torch.Size([]))
        loss.backward()
        self.assertGreater(reconstructed.grad.abs().sum().item(), 0.0)
        self.assertIsNone(model.encoder.backbone.input_projection.weight.grad)
        with self.assertRaises(ValueError):
            differentiable_token_cycle(
                model, reconstructed, token_ids, mask, 1.0, objective="invalid"
            )

    def test_masked_restoration_weight_is_compatible_and_differentiable(self):
        logits = torch.tensor([[0.2, -1.0, 1.5, 0.7, -0.3, 2.0]], requires_grad=True)
        targets = torch.tensor([[1.0, 0.0, 1.0, 0.0, 0.0, 1.0]])
        mask = torch.tensor([[True, True, False, True, False, False]])
        original, unmasked, masked = parity_restoration_loss(
            logits, targets, mask, masked_weight=0.0
        )
        expected_original = torch.nn.functional.binary_cross_entropy_with_logits(
            logits, targets
        )
        self.assertTrue(torch.equal(original, expected_original))

        weighted, _, _ = parity_restoration_loss(
            logits, targets, mask, masked_weight=3.0
        )
        expected_weighted = (unmasked + 3.0 * masked) / 4.0
        self.assertTrue(torch.allclose(weighted, expected_weighted))
        weighted.backward()
        self.assertIsNotNone(logits.grad)
        self.assertGreater(logits.grad.abs().sum().item(), 0.0)
        with self.assertRaises(ValueError):
            parity_restoration_loss(logits, targets, mask, masked_weight=-1.0)

    def test_validation_center_crop_is_reproducible_and_rng_free(self):
        with tempfile.TemporaryDirectory(dir=".") as directory:
            root = Path(directory)
            write_pcm16_mono(
                root / "clip.wav", torch.linspace(-0.5, 0.5, 4_800), 24_000
            )
            (root / "manifest.csv").write_text(
                "path,speaker_id,split\nclip.wav,speaker,val\n",
                encoding="utf-8",
            )
            dataset = SpeechManifestDataset(
                root / "manifest.csv",
                split="val",
                segment_seconds=0.1,
                random_crop=False,
            )
            random.seed(99)
            state = random.getstate()
            first = dataset[0]["waveform"]
            second = dataset[0]["waveform"]
            self.assertTrue(torch.equal(first, second))
            self.assertEqual(first.numel(), 2_400)
            self.assertEqual(random.getstate(), state)
            with self.assertRaises(ValueError):
                SpeechManifestDataset(
                    root / "manifest.csv", split="val", random_crop="yes"
                )

    def test_stage1_validation_is_deterministic_and_preserves_training_rng(self):
        model = DiscreteWMLite(tiny_config())
        loader = [{"waveform": torch.randn(2, 4_000) * 0.1}]
        weights = {
            "spectral": 1.0,
            "multiresolution": 0.2,
            "vq": 1.0,
            "localization": 1.0,
            "restoration": 1.0,
            "token_cycle": 0.0,
        }
        arguments = (
            model,
            loader,
            torch.device("cpu"),
            MultiResolutionSTFTLoss((128, 64)),
            weights,
            1,
            0.0,
            1.0,
            False,
            "token",
            0.0,
            42,
        )
        random.seed(777)
        torch.manual_seed(777)
        python_state = random.getstate()
        torch_state = torch.get_rng_state()
        first = evaluate_stage1(*arguments)
        self.assertEqual(random.getstate(), python_state)
        self.assertTrue(torch.equal(torch.get_rng_state(), torch_state))
        second = evaluate_stage1(*arguments)
        self.assertEqual(first, second)
        self.assertTrue(model.training)

    def test_training_state_round_trip_restores_optimization_and_rng(self):
        model = DiscreteWMLite(tiny_config())
        model.quantizer.configure_cvq(enabled=True)
        model.quantizer.average_usage.fill_(0.25)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        model.decoder.input_projection.weight.sum().backward()
        optimizer.step()
        expected_weight = model.decoder.input_projection.weight.detach().clone()

        random.seed(123)
        torch.manual_seed(123)
        with tempfile.TemporaryDirectory(dir=".") as directory:
            path = Path(directory) / "stage1_train.pt"
            save_training_state(
                path,
                model,
                optimizer,
                stage=1,
                step=7,
                best_validation_loss=1.25,
            )
            expected_python = random.random()
            expected_torch = torch.rand(3)
            payload = load_training_state(path)

            model.decoder.input_projection.weight.data.zero_()
            model.quantizer.average_usage.zero_()
            model.load_state_dict(payload["model_state"], strict=True)
            optimizer.load_state_dict(payload["optimizer_state"])
            model.quantizer.average_usage.copy_(payload["quantizer_state"]["average_usage"])
            restore_random_states(payload)

            self.assertTrue(
                torch.equal(model.decoder.input_projection.weight, expected_weight)
            )
            self.assertEqual(payload["step"], 7)
            self.assertEqual(payload["best_validation_loss"], 1.25)
            self.assertTrue(
                torch.equal(model.quantizer.average_usage, torch.full((8,), 0.25))
            )
            self.assertEqual(random.random(), expected_python)
            self.assertTrue(torch.equal(torch.rand(3), expected_torch))
            optimizer_state = next(iter(optimizer.state.values()))
            self.assertEqual(int(optimizer_state["step"]), 1)

    def test_fixed_frames_are_unique_sorted_and_reproducible(self):
        first = select_fixed_frames(300, 8, 42)
        second = select_fixed_frames(300, 8, 42)
        different = select_fixed_frames(300, 8, 43)
        self.assertEqual(first, second)
        self.assertNotEqual(first, different)
        self.assertEqual(first, sorted(set(first)))
        self.assertEqual(len(first), 8)
        with self.assertRaises(ValueError):
            select_fixed_frames(4, 8, 42)


if __name__ == "__main__":
    unittest.main()
