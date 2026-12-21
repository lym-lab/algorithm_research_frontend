"""UniAP method port with frozen ASR, exact gradient accumulation and resume."""
import argparse
import json
from pathlib import Path
import random
import copy
import torch

from .data import load_manifest, read_wave
from .model import add_model_arguments, model_from_args
from .prepare import validate_manifests
from .torch_uap import perturb_batch
from .protocol import (file_hash as sha256, dataset_identity, initialize_chunk,
                       band_limit, load_rirs, rir_convolve, save_checkpoint, load_checkpoint)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "alphabet", "train", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    add_model_arguments(parser)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--input-scale", choices=["pcm16", "normalized"], required=True)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--microbatch-size", type=int, default=1,
                        help="batch-average gradient accumulation; lower GPU memory")
    parser.add_argument("--learning-rate", type=float, default=1.)
    parser.add_argument("--l2-weight", type=float, default=1e-5)
    parser.add_argument("--theta", type=float, default=100.)
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--chunk-samples", type=int, default=8000)
    parser.add_argument("--structure", choices=["chunk", "audio-length"], default="chunk")
    parser.add_argument("--no-prepend", action="store_true")
    parser.add_argument("--no-random-shift", action="store_true")
    parser.add_argument("--init", choices=["white", "zero", "wav"], default="white")
    parser.add_argument("--init-wav", type=Path)
    parser.add_argument("--frequency-mode", choices=["none", "constraint", "mix"], default="none")
    parser.add_argument("--filter-probability", type=float, default=.5)
    parser.add_argument("--filter-low", type=float, default=0.)
    parser.add_argument("--filter-high", type=float, default=4000.)
    parser.add_argument("--optimizer", choices=["adam", "ifgsm"], default="adam")
    parser.add_argument("--rir-manifest", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--port-report", type=Path)
    parser.add_argument("--preflight-report", type=Path)
    parser.add_argument("--secondary-model", type=Path, help="alternate epochs with another differentiable ASR")
    parser.add_argument("--secondary-alphabet", type=Path)
    parser.add_argument("--secondary-backend", choices=["torchscript", "deepspeech"], default="torchscript")
    parser.add_argument("--secondary-input-scale", choices=["pcm16", "normalized"], default="normalized")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    if min(args.batch_size, args.microbatch_size, args.max_epochs, args.theta,
           args.learning_rate, args.chunk_samples) <= 0 or args.l2_weight < 0:
        parser.error("positive counts, theta and learning rate required; l2 must be nonnegative")
    if not 0 <= args.filter_probability <= 1 or not 0 <= args.filter_low < args.filter_high <= 8000:
        parser.error("invalid filter probability or band")
    if not all(torch.isfinite(torch.tensor(x)) for x in (args.theta, args.learning_rate, args.l2_weight)):
        parser.error("nonfinite parameters")
    validate_manifests({"train": args.train})
    if args.backend == "deepspeech":
        for label, path in (("numeric port parity", args.port_report), ("clean recognition and gradient", args.preflight_report)):
            if path is None:
                parser.error(label + " report required; run verify_port and preflight first")
            report = json.loads(path.read_text())
            if not report.get("passed") or report.get("model_sha256") != sha256(args.model):
                raise ValueError(label + " report failed or belongs to other weights")
        if json.loads(args.preflight_report.read_text()).get("alphabet_sha256") != sha256(args.alphabet):
            raise ValueError("preflight alphabet differs")
    rows = load_manifest(args.train)
    if args.structure == "audio-length":
        import wave
        sizes = []
        for row in rows:
            with wave.open(row["audio"], "rb") as handle:
                sizes.append(handle.getnframes())
        args.chunk_samples = max(sizes)
        args.no_random_shift = True
        args.no_prepend = True
        args.l2_weight = 0.
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    model = model_from_args(args)
    secondary = None
    if args.secondary_model:
        if args.secondary_alphabet is None:
            parser.error("--secondary-model requires --secondary-alphabet")
        secondary_args = copy.copy(args)
        secondary_args.model, secondary_args.alphabet = args.secondary_model, args.secondary_alphabet
        secondary_args.backend, secondary_args.input_scale = args.secondary_backend, args.secondary_input_scale
        secondary_args.decoder, secondary_args.scorer = "greedy", None
        secondary = model_from_args(secondary_args)
    rirs = load_rirs(args.rir_manifest, args.device)
    initial = initialize_chunk(args.chunk_samples, args.device, args.init, args.init_wav)
    if args.frequency_mode == "constraint":
        initial = band_limit(initial, args.filter_low, args.filter_high)
    if initial.abs().mean().item() >= args.theta:
        raise ValueError("initialization already exceeds theta; prepare a quieter initialization explicitly")
    chunk = torch.nn.Parameter(initial)
    optimizer = torch.optim.Adam([chunk], lr=args.learning_rate)
    args.output.mkdir(parents=True, exist_ok=True)
    config = {k: str(v.resolve()) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update({"framework_port": True, "sample_rate": 16000, "waveform_scale": "pcm16",
                   "model_sha256": sha256(args.model), "alphabet_sha256": sha256(args.alphabet),
                   "manifest_sha256": sha256(args.train), "train_identity": dataset_identity(rows),
                   "torch_version": str(torch.__version__), "protocol_version": 2,
                   "filter_design": "ideal FFT mask; paper filter design unspecified",
                   "rir_normalization": "unit L1; common path on speech+noise; causal crop",
                   "init_wav_sha256": sha256(args.init_wav) if args.init_wav else None,
                   "rir_hashes": {str(i): __import__('hashlib').sha256(r.detach().cpu().numpy().tobytes()).hexdigest()
                                  for i, r in enumerate(rirs)},
                   "scorer_sha256": sha256(args.scorer) if args.scorer else None})
    if secondary:
        config.update({"secondary_model_sha256": sha256(args.secondary_model),
                       "secondary_alphabet_sha256": sha256(args.secondary_alphabet)})
    start_epoch = 0
    if args.resume:
        checkpoint = load_checkpoint(args.resume)
        old = checkpoint["config"]
        changes = [k for k in config if k not in ("output", "resume", "max_epochs", "microbatch_size") and old.get(k) != config[k]]
        if changes:
            raise ValueError("resume configuration differs: " + ", ".join(changes))
        chunk.data.copy_(checkpoint["chunk_pcm16"].to(args.device))
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch = checkpoint["epoch"]
        random.setstate(checkpoint["python_rng"])
        torch.set_rng_state(checkpoint["torch_rng"])
        if args.device.startswith("cuda"):
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
    elif (args.output / "last.pt").exists():
        raise ValueError("output already contains a checkpoint; use --resume or a new directory")
    (args.output / "config.json").write_text(json.dumps(config, indent=2))
    with (args.output / "history.jsonl").open("a" if args.resume else "w") as log:
        for epoch in range(start_epoch, args.max_epochs):
            if chunk.detach().abs().mean().item() >= args.theta:
                break
            order = list(range(len(rows)))
            active_model = secondary if secondary is not None and epoch % 2 else model
            random.shuffle(order)
            total, count, updates = 0., 0, 0
            for start in range(0, len(order), args.batch_size):
                batch = [rows[i] for i in order[start:start + args.batch_size]]
                offsets = torch.randint(args.chunk_samples, (len(batch),)).tolist() if not args.no_random_shift else [0] * len(batch)
                filtered = args.frequency_mode == "mix" and random.random() < args.filter_probability
                optimizer.zero_grad()
                for m in range(0, len(batch), args.microbatch_size):
                    micro = batch[m:m + args.microbatch_size]
                    waves = [read_wave(row["audio"], args.device) for row in micro]
                    _, perturbed, lengths = perturb_batch(waves, chunk, offsets[m:m + len(micro)], not args.no_prepend)
                    processed = []
                    for audio, length in zip(perturbed, lengths.tolist()):
                        audio = audio[:length]
                        if filtered:
                            audio = band_limit(audio, args.filter_low, args.filter_high)
                        if rirs:
                            audio = rir_convolve(audio, random.choice(rirs))
                        processed.append(audio)
                    perturbed = torch.nn.utils.rnn.pad_sequence(processed, batch_first=True)
                    losses = active_model.losses(perturbed, lengths, [r["text"] for r in micro])
                    loss = -losses.sum() / len(batch)
                    if not bool(torch.isfinite(loss)):
                        raise RuntimeError("nonfinite CTC loss; check transcripts, lengths and model")
                    loss.backward()
                    total += losses.detach().sum().item()
                    count += len(micro)
                if args.l2_weight:
                    (args.l2_weight * torch.linalg.vector_norm(chunk)).backward()
                if chunk.grad is None or not bool(torch.isfinite(chunk.grad).all()) or chunk.grad.abs().max().item() == 0:
                    raise RuntimeError("missing, nonfinite or zero waveform gradient")
                if args.optimizer == "ifgsm":
                    with torch.no_grad():
                        chunk.sub_(args.learning_rate * chunk.grad.sign())
                else:
                    optimizer.step()
                if args.frequency_mode == "constraint":
                    with torch.no_grad():
                        chunk.copy_(band_limit(chunk, args.filter_low, args.filter_high))
                updates += 1
            record = {"epoch": epoch + 1, "mean_ctc": total / count, "updates": updates,
                      "mean_abs_pcm": chunk.detach().abs().mean().item(), "l2_pcm": chunk.detach().norm().item()}
            log.write(json.dumps(record) + "\n")
            log.flush()
            print(json.dumps(record), flush=True)
            save_checkpoint(args.output / "last.pt", {"chunk_pcm16": chunk.detach().cpu(), "epoch": epoch + 1,
                            "optimizer": optimizer.state_dict(), "config": config,
                            "python_rng": random.getstate(), "torch_rng": torch.get_rng_state(),
                            "cuda_rng": torch.cuda.get_rng_state_all() if args.device.startswith("cuda") else []})
    reached = chunk.detach().abs().mean().item() >= args.theta
    (args.output / "status.json").write_text(json.dumps({"stop_reason": "mean_absolute_distortion" if reached else "max_epochs",
                                                       "paper_distortion_reached": reached}, indent=2))


if __name__ == "__main__":
    main()
