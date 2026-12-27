from contextlib import redirect_stderr
import io
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from train import (
    HERE,
    PairedFrames,
    checkpoint,
    components,
    configuration,
    diagnose,
    face_masks,
    author_face_mask,
    geometries,
    model_image,
    parse_args,
    prepare_run,
    rasterize,
    replace_mask,
    restore,
    feature_windows,
    perturbation_steps,
    apply_mask,
)


def args(*extra):
    return parse_args(["--name", "testcase", "--mask", "random", *extra])


class Masks(unittest.TestCase):
    def test_local_features(self):
        x = torch.arange(1280).reshape(2, 640)
        self.assertTrue(torch.equal(feature_windows(x, 640), x.unsqueeze(1)))
        y = feature_windows(x, 160)
        self.assertEqual(y.shape, (8, 1, 160))
        self.assertTrue(torch.equal(y.reshape_as(x), x))
        self.assertEqual(
            configuration(args("--feature-samples", "160"), "test")["feature_samples"],
            160,
        )
        self.assertEqual(configuration(args(), "test")["feature_samples"], 160)

    def test_geometric_policy(self):
        counts, kinds = set(), set()
        for seed in range(128):
            shapes = geometries(random.Random(seed), "geometric")
            self.assertEqual(shapes, geometries(random.Random(seed), "geometric"))
            counts.add(len(shapes))
            for kind, x, y, w, h in shapes:
                kinds.add(kind)
                self.assertTrue(20 <= w <= 150 and 20 <= h <= 150)
                self.assertTrue(0 <= x <= 256 - w and 0 <= y <= 256 - h)
            mask = rasterize(shapes)
            self.assertEqual(mask.shape, (1, 256, 256))
            self.assertTrue(((mask == 0) | (mask == 1)).all() and mask.sum() > 0)
        self.assertEqual(kinds, {"ellipse", "rectangle", "triangle"})
        self.assertEqual(counts, {1, 2, 3})

    def test_legacy_and_overlap(self):
        for seed in range(30):
            shapes = geometries(random.Random(seed), "legacy")
            self.assertEqual(len(shapes), 1)
            _, x, y, w, h = shapes[0]
            self.assertTrue(64 <= w <= 128 and w == h)
            self.assertEqual(rasterize(shapes * 2).sum(), w * h)

    def test_face_padding_and_missed_frame(self):
        masks = face_masks([[], [[-1, 10, 15, 18, 0.8], [240, 245, 270, 267, 0.9]]])
        self.assertEqual(masks.shape, (2, 1, 256, 256))
        self.assertEqual(masks[0].sum(), 0)
        self.assertEqual(masks[1].sum(), 25 * 28 + 26 * 21)

    def test_s3fd_uses_rgb_before_model_order(self):
        class Detector:
            def detect_from_batch(self, images):
                self.rgb = images[0, 0, 0].tolist()
                return [[[30, 40, 60, 70, 0.9]]]

        det = Detector()
        image = torch.tensor([1, 2, 3], dtype=torch.uint8).reshape(1, 3, 1, 1)
        mask = replace_mask(det, image, None)
        self.assertEqual(det.rgb, [1, 2, 3])
        self.assertEqual(mask.sum().item(), 2500)
        self.assertEqual(model_image(image, "bgr").flatten().tolist(), [3, 2, 1])
        self.assertEqual(model_image(image, "rgb").flatten().tolist(), [1, 2, 3])
        self.assertIs(replace_mask(None, image, mask), mask)

    def test_author_box_convention(self):
        bgr = np.full((256, 256, 3), [21, 22, 23], np.uint8)

        def locate(x):
            self.assertEqual(x[0, 0].tolist(), [21, 22, 23])
            return [(10, 90, 40, 70)]

        target = np.zeros((1, 256, 256), np.float32)
        target[:, 0:50, 60:100] = 1
        np.testing.assert_array_equal(author_face_mask(bgr, locate), target)


class Sampling(unittest.TestCase):
    def test_augmentation_schedule_does_not_advance_other_random_streams(self):
        state = random.getstate()
        half = perturbation_steps("half", 10000, 10)
        self.assertEqual(len(half), 5000)
        self.assertTrue(half <= set(perturbation_steps("always", 10000, 10)))
        self.assertEqual(half, perturbation_steps("half", 10000, 10))
        self.assertNotEqual(half, perturbation_steps("half", 10000, 11))
        self.assertFalse(perturbation_steps("off", 10000, 10))
        self.assertEqual(state, random.getstate())
        with self.assertRaises(ValueError):
            perturbation_steps("half", 9999, 10)
        self.assertNotIn("video_augmentation", configuration(args(), "test"))
        self.assertEqual(
            configuration(args("--video-augmentation", "half"), "test")[
                "perturbed_steps"
            ],
            5000,
        )

    def test_mask_replaces_same_pixels_with_or_without_augmentation(self):
        marked = torch.tensor([0.4, 0.5], requires_grad=True)
        corrupt = torch.tensor([0.6, 0.7], requires_grad=True)
        source = torch.tensor([0.1, 0.2])
        mask = torch.tensor([1.0, 0.0])
        for perturb, expected in ((True, corrupt), (False, marked)):
            out = apply_mask(marked, corrupt, source, mask, perturb)
            self.assertTrue(torch.equal(out, torch.stack([source[0], expected[1]])))
            out.sum().backward()
            self.assertTrue(torch.equal(expected.grad, 1 - mask))

    def test_resume_uses_same_frames_and_masks(self):
        rows = [(Path("a_0_10.mp4"), 11), (Path("b_0_20.mp4"), 21)]
        whole = PairedFrames(rows, args(), 0, 5)
        resumed = PairedFrames(rows, args(), 2, 5)
        self.assertEqual(len(resumed), 24)
        for i in range(len(resumed)):
            p, f, rng = whole.sample(i + 16)
            q, h, rng2 = resumed.sample(i)
            self.assertEqual((p, f), (q, h))
            self.assertEqual(
                geometries(rng, "geometric"), geometries(rng2, "geometric")
            )
            self.assertEqual(whole.audio_location(p, f, i + 16), (p, 640 * f))

    def test_video_audio_within_source(self):
        rows = [
            (Path("a_000_0_80.mp4"), 81),
            (Path("a_000_81_161.mp4"), 81),
            (Path("b_000_0_80.mp4"), 81),
        ]
        a = args("--audio-sampling", "video")
        data, resumed = PairedFrames(rows, a, 0, 5), PairedFrames(rows, a, 1, 5)
        seen = set()
        for i in range(len(resumed)):
            audio = data.audio_location(rows[0][0], 0, i + 8)
            self.assertEqual(audio, resumed.audio_location(rows[0][0], 0, i))
            self.assertTrue(0 <= audio[1] <= 80 * 640)
            seen.add(audio[0])
        self.assertEqual(seen, {rows[0][0], rows[1][0]})


class LossPolicies(unittest.TestCase):
    def test_gradient_scales_and_disconnected_paths(self):
        g, m = torch.nn.Linear(1, 1, bias=False), torch.nn.Linear(1, 2, bias=False)
        visual = torch.zeros(2, 3, 256, 256)
        audio = torch.zeros(2, 640)
        x = g.weight[0, 0] + 2
        logits = m(torch.ones(2, 1))
        labels = torch.zeros(2, dtype=torch.long)
        means, counts = components(
            visual + x, visual, audio + x, audio, visual - x, logits, labels
        )
        report = diagnose(means, counts, g, m)
        self.assertEqual(len(report), 4)
        self.assertAlmostEqual(counts["visual"] / counts["audio"], 307.2)
        avg = report["mean_paper"]["terms"]
        total = report["sum_paper"]["terms"]
        alt = report["sum_released"]["terms"]
        for name in ("audio", "visual", "watermark"):
            self.assertAlmostEqual(
                total[name]["generator_grad_l2"] / avg[name]["generator_grad_l2"],
                counts[name],
            )
            self.assertEqual(total[name]["moco_grad_l2"], 0)
        self.assertAlmostEqual(
            alt["audio"]["weighted_loss"] / total["audio"]["weighted_loss"], 0.01
        )
        self.assertAlmostEqual(
            alt["visual"]["weighted_loss"] / total["visual"]["weighted_loss"], 100
        )
        self.assertEqual(avg["contrastive"], total["contrastive"])
        self.assertGreater(avg["contrastive"]["moco_grad_l2"], 0)
        self.assertEqual(avg["contrastive"]["generator_grad_l2"], 0)
        direct = (
            10 * Fsum(visual + x, visual)
            + 10 * Fsum(audio + x, audio)
            + 0.1 * Fsum(visual - x, visual)
            + torch.nn.functional.cross_entropy(logits, labels)
        )
        self.assertAlmostEqual(
            report["sum_paper"]["total"] / direct.item(), 1, places=5
        )
        self.assertIsNone(g.weight.grad)
        self.assertIsNone(m.weight.grad)


def Fsum(x, y):
    return torch.nn.functional.mse_loss(x, y, reduction="sum")


class Checkpoints(unittest.TestCase):
    def test_reject_invalid_cli(self):
        invalid = [
            ["--batch", "3"],
            ["--probe", "--resume"],
            ["--steps", "2", "--stop-after", "3"],
            ["--name", "../old"],
            ["--probe-checkpoint", "old.pt"],
        ]
        for extra in invalid:
            with self.subTest(extra=extra), self.assertRaises(
                SystemExit
            ), redirect_stderr(io.StringIO()):
                args(*extra)

    def test_checkpoint_roundtrip_and_config_guard(self):
        a = args()
        cfg = configuration(a, "hash")
        g, m = torch.nn.Linear(1, 1), torch.nn.Linear(1, 1)
        opt = torch.optim.Adam([*g.parameters(), *m.parameters()])
        expected = g.weight.detach().clone()
        with tempfile.TemporaryDirectory(dir=HERE) as temp:
            base = Path(temp)
            out = prepare_run(a, cfg, base)
            with self.assertRaises(FileExistsError):
                prepare_run(a, cfg, base)
            with patch("torch.cuda.get_rng_state", return_value=torch.tensor([1])):
                checkpoint(out, cfg, 4, g, m, opt)
            expected_draw = (random.random(), np.random.rand(), torch.rand(1).item())
            g.weight.data.zero_()
            a.resume = True
            with self.assertRaises(ValueError):
                prepare_run(a, {**cfg, "reduction": "sum"}, base)
            self.assertEqual(prepare_run(a, cfg, base), out)
            with patch("torch.cuda.set_rng_state") as mocked:
                self.assertEqual(restore(out / "latest.pt", g, m, cfg, opt), 4)
                mocked.assert_called_once()
            self.assertTrue(torch.equal(g.weight, expected))
            self.assertEqual(
                expected_draw, (random.random(), np.random.rand(), torch.rand(1).item())
            )


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
