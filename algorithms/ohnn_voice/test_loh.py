import math
import unittest

import torch
from torch.nn import functional as F

from loh import LOH, WeightedAAM, cosine_loss, reflect

torch.set_num_threads(2)


class LOHTests(unittest.TestCase):
    def test_explicit_matrix_and_order(self):
        torch.manual_seed(20)
        model = LOH(dim=6, layers=3, reflections=4)
        model.mean.copy_(torch.randn(6))
        original = torch.randn(3, 6)
        centered = original - model.mean
        identity = torch.eye(6).expand(3, -1, -1)
        total = identity
        for directions in model.directions(centered):
            layer = identity
            for v in directions.unbind(1):
                v = v.unsqueeze(-1)
                householder = identity - 2 * (v @ v.transpose(1, 2)) / v.square().sum(1, keepdim=True)
                layer = householder @ layer
            total = total @ layer
        expected = (total @ centered.unsqueeze(-1)).squeeze(-1)
        actual = model(original) - model.mean
        error = (total.transpose(1, 2) @ total - identity).abs().max().item()
        print(f"M2 matrix error={(actual-expected).abs().max().item():.3g} orthogonality={error:.3g}")
        torch.testing.assert_close(actual, expected, atol=3e-6, rtol=3e-6)
        self.assertLess(error, 3e-6)
        reversed_order = (total.transpose(1, 2) @ centered.unsqueeze(-1)).squeeze(-1)
        self.assertGreater((actual - reversed_order).norm().item(), 0.1)

    def test_fixed_configuration_and_gradient(self):
        torch.manual_seed(21)
        model, head = LOH(), WeightedAAM(3)
        model.mean.copy_(torch.randn(192))
        original = torch.randn(4, 192, requires_grad=True)
        result = model(original)
        self.assertEqual(len(model.convs), 12)
        self.assertEqual(result.shape, (4, 192))
        self.assertEqual(result.dtype, torch.float32)
        self.assertEqual([conv.kernel_size for conv in model.convs], [(3,)] * 12)
        self.assertEqual(next(model.directions(original - model.mean)).shape, (4, 50, 192))
        norm_error = ((original-model.mean).norm(dim=-1) - (result-model.mean).norm(dim=-1)).abs().max().item()
        shift = (original-result).norm(dim=-1).min().item()
        print(f"M2 centered norm max error={norm_error:.3g} min displacement={shift:.3g}")
        self.assertLess(norm_error, 5e-5)
        self.assertGreater(shift, 0.1)
        loss = head(original, result, torch.tensor([0, 1, 2, 0])) + cosine_loss(original, result)
        loss.backward()
        for param in [original, *model.parameters(), *head.parameters()]:
            self.assertTrue(torch.isfinite(param.grad).all())
            self.assertGreater(param.grad.abs().max().item(), 0)

    @torch.inference_mode()
    def test_full_size_orthogonality(self):
        torch.manual_seed(24)
        model = LOH()
        centered = torch.randn(1, 192)
        identity = torch.eye(192)
        basis = identity
        for directions in reversed(list(model.directions(centered))):
            basis = reflect(basis, directions.expand(192, -1, -1))
        error = (basis @ basis.T - identity).abs().max().item()
        print(f"M2 full-size orthogonality={error:.3g}")
        self.assertLess(error, 1e-5)

    def test_paired_loss_denominator_and_cosine_hinge(self):
        torch.manual_seed(22)
        head = WeightedAAM(3, dim=5)
        original, anonymous = torch.randn(2, 5), torch.randn(2, 5)
        labels = torch.tensor([0, 2])
        expected = []
        for x, target in zip(torch.cat((original, anonymous)), [0, 2, 3, 5]):
            logits = []
            for index, weight in enumerate(head.weight):
                angle = math.acos(F.cosine_similarity(x, weight, dim=0).item())
                if index == target:
                    angle += 0.2
                if index == (target + 3) % 6:
                    angle -= 0.2
                logits.append(30 * math.cos(angle))
            expected.append(torch.logsumexp(torch.tensor(logits), 0).item() - logits[target])
        self.assertAlmostEqual(head(original, anonymous, labels).item(), sum(expected) / 4, places=5)
        v = torch.eye(3)
        other = torch.stack((v[0], -v[1], v[0]))
        self.assertAlmostEqual(cosine_loss(v, other).item(), 20 / 3, places=5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
