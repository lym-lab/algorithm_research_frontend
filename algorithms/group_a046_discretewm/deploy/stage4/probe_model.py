"""Readiness smoke test for the actual member-A package and an explicit checkpoint."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
import tempfile

from experiments.backends import create_backend
from experiments.run import decode_metrics, file_digest_open
from watermark.baseline import _read_wav


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wav",type=Path,required=True)
    parser.add_argument("--checkpoint",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--sha256", help="Independent expected checkpoint SHA256")
    parser.add_argument("--reviewed-source", action="store_true")
    parser.add_argument("--width", type=int, choices=(8,32), default=8)
    parser.add_argument("--position-mode", choices=("fixed","localized"), default="fixed")
    parser.add_argument("--checkpoint-role", choices=("formal", "smoke"))
    parser.add_argument("--wav-out", type=Path, help="Keep the saved WAV after probing")
    a=parser.parse_args()
    report={}
    try:
        if a.checkpoint is None or not a.checkpoint.is_file():
            raise FileNotFoundError("Member A checkpoint is unavailable; a real model is required.")
        if not a.reviewed_source or not a.sha256:
            raise ValueError("Supply independently verified SHA256 and reviewed model source.")
        report["checkpoint_sha256"] = file_digest_open(a.checkpoint)
        if report["checkpoint_sha256"] != a.sha256.lower():
            raise ValueError("Checkpoint SHA256 mismatch.")
        os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"]="1"
        api=create_backend("discretewm_lite",None,a.checkpoint,a.position_mode)
        report["checkpoint_role"] = a.checkpoint_role
        if a.checkpoint_role:
            report["checkpoint_metadata"] = api.checkpoint_metadata(a.checkpoint_role)
        with tempfile.TemporaryDirectory() as temporary:
            target = a.wav_out if a.wav_out else Path(temporary) / "roundtrip.wav"
            bits = "10100101" if a.width == 8 else "00000000101001011111000011000011"
            api.embed(a.wav, target, bits, 42, len(_read_wav(a.wav)))
            if a.wav_out:
                report["wav_path"] = str(a.wav_out)
            report["wav_sha256"] = file_digest_open(target)
            child = subprocess.run(
                [sys.executable, "-m", "discretewm_lite.infer", "extract", str(target.resolve()), str(a.width),
                 "--checkpoint", api.checkpoint, "--seed", "42", "--position-mode", a.position_mode],
                check=True, capture_output=True, text=True, timeout=120,
            )
            result = json.loads(child.stdout)
            prediction = result["watermark"]
            if result["position_mode"] != a.position_mode or result["bit_length"] != a.width:
                raise ValueError("Independent decoder returned the wrong position mode or width.")
            if "?" not in prediction:
                result["candidate_bits"] = prediction
            report.update(decode_metrics(result, bits, a.width, False, False))
            report.update(expected=bits, actual=prediction, width=a.width, position_mode=a.position_mode,
                          independent_process=True, detector_available=False,
                          state="probe_passed" if prediction == bits else "mismatch")
    except (OSError, ValueError, ImportError, RuntimeError, subprocess.SubprocessError) as error:
        detail = error.stderr if isinstance(error, subprocess.CalledProcessError) else str(error)
        report.update(state="unavailable", detail=f"{type(error).__name__}: {detail}")
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n", encoding="utf-8")
    print(report["state"])
    return 0 if report["state"]=="probe_passed" else 2

if __name__=="__main__":
    raise SystemExit(main())
