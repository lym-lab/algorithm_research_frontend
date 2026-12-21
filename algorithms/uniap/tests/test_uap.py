import unittest
import torch
from uniap.torch_uap import objective, perturb_batch, random_chunk, repeat_chunk


class UAPTests(unittest.TestCase):
    def test_shift_repeat_gradient_accumulates(self):
        chunk = torch.tensor([1., 2., 3.], requires_grad=True)
        noise = repeat_chunk(chunk, 8, 1)
        self.assertEqual(noise.tolist(), [2., 3., 1., 2., 3., 1., 2., 3.])
        noise.sum().backward()
        self.assertEqual(chunk.grad.tolist(), [2., 3., 3.])

    def test_prepend_padding_and_offset_continuity(self):
        chunk = torch.tensor([1., 2., 3.], requires_grad=True)
        clean, noisy, lengths = perturb_batch([torch.tensor([10., 20.]), torch.tensor([30.])], chunk, [1, 0])
        self.assertEqual(lengths.tolist(), [5, 4])
        self.assertEqual(clean[0].tolist(), [0., 0., 0., 10., 20.])
        self.assertEqual(noisy[0].tolist(), [2., 3., 1., 12., 23.])
        self.assertEqual(noisy[1, 4].item(), 0.)

    def test_objective_direction_and_finite_difference(self):
        delta = torch.tensor([2., 3.], dtype=torch.float64, requires_grad=True)
        def function(x):
            return objective((x * x).reshape(-1), x, 0.01)
        function(delta).backward()
        direction = torch.tensor([0.3, -0.7], dtype=delta.dtype)
        eps = 1e-5
        finite_difference = (function(delta.detach() + eps * direction) - function(delta.detach() - eps * direction)) / (2 * eps)
        self.assertAlmostEqual(finite_difference.item(), (delta.grad * direction).sum().item(), places=7)
        updated = delta.detach() - 0.01 * delta.grad
        self.assertGreater((updated * updated).mean().item(), (delta * delta).mean().item())

    def test_random_pool_uses_whole_chunks(self):
        pool = torch.tensor([[1., 2.], [3., 4.]])
        result = random_chunk(pool, 9, torch.Generator().manual_seed(7))
        self.assertEqual(len(result), 9)
        for i in range(0, 8, 2):
            self.assertIn(result[i:i + 2].tolist(), pool.tolist())


if __name__ == "__main__":
    unittest.main()
