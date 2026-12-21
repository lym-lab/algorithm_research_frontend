"""Score clean, physical, externally denoised or beamformed WAV manifests.

Each JSONL row supplies id/audio/text and optionally condition. Every waveform
is transcribed as recorded; no UAP is mixed into these files by this module.
"""
import argparse
import json
from pathlib import Path
import torch
from .model import add_model_arguments, model_from_args
from .data import load_manifest, read_wave
from .prepare import validate_manifests
from .protocol import metrics, summarize, file_hash


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "alphabet", "manifest", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    add_model_arguments(p)
    p.add_argument("--device", default="cpu")
    p.add_argument("--input-scale", choices=["pcm16", "normalized"], default="pcm16")
    args = p.parse_args()
    validate_manifests({"recordings": args.manifest})
    model = model_from_args(args)
    args.output.mkdir(parents=True, exist_ok=True)
    records = []
    with (args.output / "samples.jsonl").open("w") as output, torch.no_grad():
        for row in load_manifest(args.manifest):
            wave = read_wave(row["audio"], args.device)
            hypothesis = model.transcribe(wave[None], torch.tensor([len(wave)], device=args.device))[0]
            record = {"id": row["id"], "reference": row["text"], "hypothesis": hypothesis,
                      "condition": row.get("condition", "clean"), "snr_db": None,
                      "audio_sha256": file_hash(row["audio"]), **metrics(row["text"], hypothesis)}
            output.write(json.dumps(record) + "\n")
            output.flush()
            records.append(record)
    report = summarize(records)
    report["protocol"] = {"model_sha256": file_hash(args.model), "manifest_sha256": file_hash(args.manifest),
                          "backend": args.backend, "decoder": args.decoder,
                          "alphabet_sha256": file_hash(args.alphabet),
                          "scorer_sha256": file_hash(args.scorer) if args.scorer else None,
                          "beam_width": args.beam_width, "lm_alpha": args.lm_alpha, "lm_beta": args.lm_beta,
                          "snr": "unavailable without paired calibrated clean recordings"}
    (args.output / "summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
