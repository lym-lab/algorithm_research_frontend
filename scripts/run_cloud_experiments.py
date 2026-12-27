"""Run the EchoMark digital evaluation and package its results."""

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
ALGORITHM = ROOT / "algorithms" / "a022_echomark"
SAMPLES = ROOT / "public" / "samples" / "a022_echomark"
DEPENDENCIES = ("numpy", "scipy", "pystoi", "pesq")


def run_trial(script, source, destination, log):
    command = [sys.executable, str(ALGORITHM / script), str(source), str(destination)]
    print(f"{destination.parent.name}/{destination.name}", flush=True)
    log.write(f"\n{destination.parent.name}/{destination.name}\n")
    log.flush()
    subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "digital-runs")
    args = parser.parse_args()
    dependencies = {package: version(package) for package in DEPENDENCIES}
    started = datetime.now(timezone.utc)
    destination = args.output_dir.resolve() / started.strftime("%Y%m%dT%H%M%S%fZ")
    destination.mkdir(parents=True)
    results = []
    with (destination / "run.log").open("w", encoding="utf-8") as log:
        for label, filename in (
            ("original_sample", "original.wav"),
            ("aishell_mandarin", "chinese_original_normalized.wav"),
        ):
            source = SAMPLES / filename
            target = destination / label
            run_trial("experiment.py", source, target / "baselines", log)
            run_trial("sweep.py", source, target / "sweep", log)
            baselines = json.loads((target / "baselines" / "experiment.json").read_text(encoding="utf-8"))
            sweep = json.loads((target / "sweep" / "sweep.json").read_text(encoding="utf-8"))
            if len(baselines["results"]) != 7 or len(sweep["trials"]) != 15:
                raise RuntimeError(f"Incomplete results in {target}")
            results.append({
                "sample": label,
                "input_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "baseline_conditions": len(baselines["results"]),
                "delay_trials": len(sweep["trials"]),
            })
    manifest = {
        "started_utc": started.isoformat(),
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "host": platform.node(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "dependencies": dependencies,
        "evaluation_scope": "Digital input-side evaluation",
        "samples": results,
    }
    (destination / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    archive = shutil.make_archive(str(destination), "zip", destination.parent, destination.name)
    print(f"Results: {archive}", flush=True)


if __name__ == "__main__":
    main()
