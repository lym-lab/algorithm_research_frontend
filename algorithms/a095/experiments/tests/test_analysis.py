import unittest

from a095_experiments.analysis import (
    _corpus_stats,
    _t_interval,
    build_ablation,
    build_agreement,
    build_sample_pairs,
    build_statistics,
)


def _row(method, sample, cam, ecapa, wer=0.1, errors=2, words=20):
    return {
        "method_id": method, "method_label": method, "sample_id": sample,
        "speaker_id": sample, "gender": "M", "metric_status": "ok",
        "cam_similarity": cam, "ecapa_similarity": ecapa, "wer": wer,
        "ref_words": words, "substitutions": errors, "deletions": 0, "insertions": 0,
        "duration_ratio": 1.0, "clipped_ratio": 0.0, "output_lufs": -20.0,
        "source_lufs": -23.0, "vocoder_preclamp_peak_max": 1.5,
        "inference_seconds": 10.0, "peak_rss_mb": 1000.0,
    }


class IntervalTest(unittest.TestCase):
    def test_paired_interval(self):
        result = _t_interval([0.1, 0.2, 0.3])
        self.assertEqual(result["n"], 3)
        self.assertAlmostEqual(result["mean"], 0.2)
        self.assertLess(result["ci_low"], result["mean"])
        self.assertGreater(result["ci_high"], result["mean"])
        self.assertEqual(result["positive"], 3)

    def test_constant_interval(self):
        result = _t_interval([0.05, 0.05, 0.05])
        self.assertEqual(result["ci_low"], 0.05)
        self.assertEqual(result["ci_high"], 0.05)
        self.assertEqual(result["p"], 0.0)

    def test_corpus_wer(self):
        rows = [_row("m", "s1", 0.2, 0.1, errors=3, words=10),
                _row("m", "s2", 0.3, 0.2, errors=1, words=10)]
        stats = _corpus_stats(rows)
        self.assertAlmostEqual(stats["corpus_wer"], 0.2)
        self.assertEqual(stats["errors"], 4)
        self.assertEqual(stats["words"], 20)


class AblationTest(unittest.TestCase):
    def test_interaction_and_main_effects(self):
        methods = ["nort_cfg", "nort_smooth21", "rt_only", "rt_smooth21_fixed", "smooth21"]
        rows = []
        for index in range(6):
            sample = f"s{index}"
            rows.append(_row("nort_cfg", sample, 0.50, 0.30))
            rows.append(_row("nort_smooth21", sample, 0.40, 0.25))
            rows.append(_row("rt_only", sample, 0.35, 0.20))
            rows.append(_row("rt_smooth21_fixed", sample, 0.30, 0.15))
            rows.append(_row("smooth21", sample, 0.28, 0.14))
        order = methods
        result = build_ablation(rows, order, None)
        self.assertEqual(len(result["cells"]), 5)
        labels = [entry["contrast"] for entry in result["contrasts"]]
        self.assertIn("交互效应（RT×投影项）", labels)
        projection = next(entry for entry in result["contrasts"]
                          if entry["contrast"].startswith("投影项主效应（No-RT")
                          and entry["metric"] == "cam_similarity")
        self.assertAlmostEqual(projection["mean"], -0.1, places=6)


class SamplePairTest(unittest.TestCase):
    def test_delta_and_reference_value(self):
        rows = [_row("seedvc", "s1", 0.40, 0.20), _row("global", "s1", 0.30, 0.25),
                _row("seedvc", "s2", 0.50, 0.30), _row("global", "s2", 0.45, 0.35)]
        entries = build_sample_pairs(rows, "seedvc")
        cam = [e for e in entries if e["sample_id"] == "s1" and e["metric"] == "cam_similarity"][0]
        self.assertAlmostEqual(cam["value"], 0.30)
        self.assertAlmostEqual(cam["reference_value"], 0.40)
        self.assertAlmostEqual(cam["delta"], -0.10)
        self.assertTrue(all(e["method_id"] != "seedvc" for e in entries))


class AgreementTest(unittest.TestCase):
    def test_direction_disagreement_is_flagged(self):
        methods = ["seedvc", "global"]
        rows = []
        for index in range(4):
            sample = f"s{index}"
            rows.append(_row("seedvc", sample, 0.40, 0.20))
            rows.append(_row("global", sample, 0.30, 0.25))
        paired = []
        for method in ("global",):
            subset = [row for row in rows if row["method_id"] == method]
            reference = [row for row in rows if row["method_id"] == "seedvc"]
            from a095_experiments.analysis import _paired
            cam = _paired(subset, reference, "cam_similarity")
            ecapa = _paired(subset, reference, "ecapa_similarity")
            entry = {"method_id": method, "method_label": method,
                     "cam_similarity_mean": cam["mean"], "cam_similarity_ci_low": cam["ci_low"],
                     "cam_similarity_ci_high": cam["ci_high"],
                     "ecapa_similarity_mean": ecapa["mean"],
                     "ecapa_similarity_ci_low": ecapa["ci_low"],
                     "ecapa_similarity_ci_high": ecapa["ci_high"]}
            paired.append(entry)
        result = build_agreement(rows, methods, paired)
        direction = result["direction_vs_seedvc"][0]
        self.assertEqual(direction["conclusion"], "direction_disagreement")


if __name__ == "__main__":
    unittest.main()
