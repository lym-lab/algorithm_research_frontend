"""Run repeated seeded digital experiments and ablations; never select by test JSR."""
import argparse
import json
from pathlib import Path
import statistics
import subprocess
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "alphabet", "train", "test", "output", "port-report", "preflight-report"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    p.add_argument("--variants", nargs="+", choices=["base", "no_prepend", "no_shift", "audio_length", "mix", "constraint"], default=["base"])
    p.add_argument("--max-epochs", type=int, default=100)
    p.add_argument("--microbatch-size", type=int, default=1)
    p.add_argument("--resume-existing", action="store_true")
    args = p.parse_args()
    common = ["--backend", "deepspeech", "--model", str(args.model), "--alphabet", str(args.alphabet),
              "--device", args.device, "--input-scale", "pcm16"]
    flags = {"base": [], "no_prepend": ["--no-prepend"], "no_shift": ["--no-random-shift"],
             "audio_length": ["--structure", "audio-length"], "mix": ["--frequency-mode", "mix"],
             "constraint": ["--frequency-mode", "constraint"]}
    results = {}
    for variant in args.variants:
        scores, checkpoints, statuses = [], [], []
        for seed in args.seeds:
            run = args.output / variant / ("seed" + str(seed))
            checkpoint = run / "last.pt"
            resume = ["--resume", str(checkpoint)] if args.resume_existing and checkpoint.exists() else []
            subprocess.run([sys.executable, "-m", "uniap.train"] + common + ["--train", str(args.train),
                           "--output", str(run), "--seed", str(seed), "--max-epochs", str(args.max_epochs),
                           "--microbatch-size", str(args.microbatch_size), "--port-report", str(args.port_report),
                           "--preflight-report", str(args.preflight_report)] + flags[variant] + resume, check=True)
            evaluation = run / "evaluation"
            subprocess.run([sys.executable, "-m", "uniap.evaluate"] + common + ["--test", str(args.test),
                           "--checkpoint", str(checkpoint), "--output", str(evaluation), "--seed", "1001", "--filtered"], check=True)
            scores.append(json.loads((evaluation / "summary.json").read_text())["uap"])
            statuses.append(json.loads((run / "status.json").read_text()))
            checkpoints.append(str(checkpoint))
        results[variant] = {"seeds": args.seeds, "runs": scores, "training_status": statuses,
                            "all_reached_paper_distortion": all(s["paper_distortion_reached"] for s in statuses)}
        for key in ("mean_utterance_cer", "corpus_cer", "corpus_wer", "jsr_strict_cer_gt_0_5", "mean_snr_db"):
            values = [row[key] for row in scores]
            if all(v is not None for v in values):
                results[variant][key] = {"mean": statistics.mean(values), "population_std": statistics.pstdev(values)}
        if variant != "audio_length" and len(checkpoints) > 1:
            subprocess.run([sys.executable, "-m", "uniap.evaluate"] + common + ["--test", str(args.test),
                           "--checkpoint", checkpoints[0], "--pool"] + checkpoints[1:] +
                           ["--output", str(args.output / variant / "pool"), "--seed", "1001", "--filtered"], check=True)
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "suite.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
