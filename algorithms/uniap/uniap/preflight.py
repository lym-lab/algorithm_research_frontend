"""Verify real clean recognition and waveform gradients before a costly run."""
import argparse
import json
from pathlib import Path
import math
import torch
from .data import load_manifest, read_wave
from .model import add_model_arguments, model_from_args
from .protocol import file_hash, metrics, summarize


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "alphabet", "manifest", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    add_model_arguments(p)
    p.add_argument("--input-scale", choices=["pcm16", "normalized"], default="pcm16")
    p.add_argument("--device", default="cpu")
    p.add_argument("--samples", type=int, default=5)
    p.add_argument("--max-corpus-cer", type=float, default=.3,
                   help="project sanity gate, not a threshold specified by the paper")
    p.add_argument("--gradient-rtol", type=float, default=.2)
    args = p.parse_args()
    if args.samples <= 0:
        p.error("positive sample count required")
    model = model_from_args(args)
    rows = load_manifest(args.manifest)[:args.samples]
    records = []
    for row in rows:
        wave = read_wave(row["audio"], args.device)
        with torch.no_grad():
            text = model.transcribe(wave[None], torch.tensor([len(wave)], device=args.device))[0]
        records.append({"id": row["id"], "condition": "clean", "reference": row["text"],
                        "hypothesis": text, "snr_db": None, **metrics(row["text"], text)})
    wave = read_wave(rows[0]["audio"], args.device)[None].requires_grad_()
    length = torch.tensor([wave.shape[1]], device=args.device)
    loss = model.losses(wave, length, [rows[0]["text"]]).sum()
    gradient, = torch.autograd.grad(loss, wave)
    if not torch.isfinite(gradient).all() or gradient.abs().max() == 0:
        raise RuntimeError("nonfinite/zero gradient through ASR waveform frontend")
    direction = gradient.detach().sign()
    expected = (gradient * direction).sum().item()
    estimates = []
    for epsilon in (.1, .5, 1.):
        with torch.no_grad():
            plus = model.losses(wave + epsilon * direction, length, [rows[0]["text"]]).sum()
            minus = model.losses(wave - epsilon * direction, length, [rows[0]["text"]]).sum()
        estimate = ((plus - minus) / (2 * epsilon)).item()
        relative = abs(estimate - expected) / max(abs(estimate), abs(expected), 1e-8)
        estimates.append({"epsilon_pcm": epsilon, "finite_difference": estimate, "relative_error": relative})
    summary = summarize(records)["clean"]
    passed = summary["corpus_cer"] <= args.max_corpus_cer and any(e["relative_error"] <= args.gradient_rtol for e in estimates)
    report = {"passed": passed, "model_sha256": file_hash(args.model), "alphabet_sha256": file_hash(args.alphabet),
              "backend": args.backend, "input_scale": args.input_scale, "device": args.device,
              "clean": summary, "samples": records, "directional_derivative": expected,
              "finite_differences": estimates, "max_corpus_cer": args.max_corpus_cer,
              "note": "small sanity sample; not paper reproduction metrics"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    if not passed:
        raise SystemExit("preflight failed: inspect recognition/gradient before training")


if __name__ == "__main__":
    main()
