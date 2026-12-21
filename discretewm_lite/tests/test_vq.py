from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from discretewm_lite.checkpoint import load_checkpoint, save_checkpoint
from discretewm_lite.config import ModelConfig
from discretewm_lite.models.model import DiscreteWMLite
from discretewm_lite.models.vq import VectorQuantizer


class ClusteredVectorQuantizerTest(unittest.TestCase):
    def test_cvq_matches_running_average_update_equations(self):
        quantizer = VectorQuantizer(num_codes=4, codebook_dim=2)
        initial = torch.tensor([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0], [30.0, 0.0]])
        with torch.no_grad():
            quantizer.embedding.weight.copy_(initial)
        quantizer.configure_cvq(decay=0.99, anchor="closest", epsilon=1e-3)
        quantizer.train()
        inputs = torch.tensor([[1.0, 0.0], [1.0, 0.0]])

        output = quantizer(inputs)

        self.assertTrue(torch.equal(output["indices"], torch.zeros(2, dtype=torch.long)))
        expected_usage = torch.tensor([0.01, 0.0, 0.0, 0.0])
        self.assertTrue(torch.allclose(quantizer.average_usage, expected_usage))
        update_weight = torch.exp(
            -(expected_usage * 4 * 10.0) / 0.01 - 1e-3
        ).unsqueeze(1)
        anchors = torch.ones(4, 1)
        anchors = torch.cat((anchors, torch.zeros(4, 1)), dim=1)
        expected = initial * (1.0 - update_weight) + anchors * update_weight
        self.assertTrue(torch.allclose(quantizer.embedding.weight, expected, atol=1e-6))
        self.assertLess(update_weight[0].item(), 1e-10)
        self.assertGreater(update_weight[1].item(), 0.999)

    def test_cvq_never_updates_when_disabled_or_evaluating(self):
        quantizer = VectorQuantizer(num_codes=4, codebook_dim=2)
        inputs = torch.randn(3, 2)
        initial = quantizer.embedding.weight.detach().clone()

        quantizer.train()
        quantizer(inputs)
        self.assertTrue(torch.equal(quantizer.embedding.weight, initial))

        quantizer.configure_cvq(enabled=True)
        quantizer.eval()
        quantizer(inputs)
        self.assertTrue(torch.equal(quantizer.embedding.weight, initial))
        self.assertTrue(torch.equal(quantizer.average_usage, torch.zeros(4)))

        for kwargs in ({"decay": 0.0}, {"decay": 1.0}, {"anchor": "random"}, {"epsilon": 0.0}):
            with self.assertRaises(ValueError):
                quantizer.configure_cvq(**kwargs)

    def test_cvq_preserves_straight_through_and_codebook_gradients(self):
        quantizer = VectorQuantizer(num_codes=4, codebook_dim=2)
        quantizer.configure_cvq(enabled=True)
        quantizer.train()
        inputs = torch.randn(6, 2, requires_grad=True)

        output = quantizer(inputs)
        loss = (
            output["quantized"].square().mean()
            + output["codebook_loss"]
            + output["commitment_loss"]
        )
        loss.backward()

        self.assertIsNotNone(inputs.grad)
        self.assertGreater(inputs.grad.abs().sum().item(), 0.0)
        self.assertIsNotNone(quantizer.embedding.weight.grad)
        self.assertGreater(quantizer.embedding.weight.grad.abs().sum().item(), 0.0)

    def test_cvq_checkpoint_remains_compatible_with_inference_model(self):
        config = ModelConfig(
            hidden_dim=16, codebook_dim=8, num_codes=8, num_res_blocks=1,
            transformer_layers=1, transformer_heads=4, transformer_ff_dim=32,
        )
        model = DiscreteWMLite(config)
        model.quantizer.configure_cvq(enabled=True)
        self.assertFalse(any("average_usage" in key for key in model.state_dict()))

        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "cvq.pt"
            save_checkpoint(
                checkpoint, model, stage=1, step=0, manipulator_trained=False
            )
            restored, _ = load_checkpoint(checkpoint)

        self.assertFalse(restored.quantizer.cvq_enabled)
        self.assertFalse(restored.training)
        self.assertTrue(
            torch.equal(restored.quantizer.embedding.weight, model.quantizer.embedding.weight)
        )


if __name__ == "__main__":
    unittest.main()
