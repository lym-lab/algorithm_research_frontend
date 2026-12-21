"""Digital evaluation: clean, equal-energy ordinary noise, repeated/random UAP.

Also reports explicitly selected FFT filtering conditions and model transfer.
This does not stand in for real playback recordings or MATLAB VOICEBOX.
"""
import argparse
import json
import math
from pathlib import Path
import torch
from .audio import snr_db
from .data import load_manifest, read_wave
from .model import add_model_arguments, model_from_args
from .prepare import validate_manifests
from .torch_uap import perturb_batch, random_chunk
from .protocol import (file_hash, load_checkpoint, check_test_separation, noise_like,
                       match_energy, band_limit, metrics, summarize)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "alphabet", "test", "checkpoint", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    add_model_arguments(p)
    p.add_argument("--device", default="cpu")
    p.add_argument("--input-scale", choices=["pcm16", "normalized"], required=True)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--pool", type=Path, nargs="*", default=[])
    p.add_argument("--allow-model-transfer", action="store_true")
    p.add_argument("--filtered", action="store_true")
    p.add_argument("--filter-low", type=float, default=0.)
    p.add_argument("--filter-high", type=float, default=4000.)
    p.add_argument("--sudden-noise", type=Path, help="mono PCM16/16kHz reference event noise")
    p.add_argument("--noise-snr", type=float, help="ordinary-noise SNR sweep point instead of UAP energy matching")
    p.add_argument("--export-first", type=int, default=0, help="export first N signals as FLOAT WAV; no clipping")
    args = p.parse_args()
    validate_manifests({"test": args.test})
    test_rows = load_manifest(args.test)
    model = model_from_args(args)
    checkpoints = [load_checkpoint(path) for path in [args.checkpoint] + args.pool]
    checkpoint, config = checkpoints[0], checkpoints[0]["config"]
    model_hash, alphabet_hash = file_hash(args.model), file_hash(args.alphabet)
    transfer = config["model_sha256"] != model_hash
    if (transfer or config["alphabet_sha256"] != alphabet_hash or config["input_scale"] != args.input_scale) and not args.allow_model_transfer:
        raise ValueError("model/alphabet/scale differs; use --allow-model-transfer only for a named transfer experiment")
    for ckpt in checkpoints:
        cfg = ckpt["config"]
        if any(cfg.get(k) != config.get(k) for k in ("no_prepend", "no_random_shift", "structure", "model_sha256")):
            raise ValueError("pool members must share model and chunk/prepend protocol")
        if "train_identity" in cfg:
            check_test_separation(cfg, test_rows)
        else:
            validate_manifests({"train": Path(cfg["train"]), "test": args.test})
    chunk = checkpoint["chunk_pcm16"].to(args.device)
    pool = torch.stack([c["chunk_pcm16"] for c in checkpoints]).to(args.device)
    if config.get("structure") == "audio-length" and args.pool:
        raise ValueError("random pool evaluation is defined for chunk structure only")
    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    records = []
    with (args.output / "samples.jsonl").open("w") as output, torch.no_grad():
        for index, row in enumerate(test_rows):
            wave = read_wave(row["audio"], args.device)
            eval_chunk = chunk
            if config.get("structure") == "audio-length" and len(wave) > len(chunk):
                assert config["no_random_shift"] and config["no_prepend"]
                eval_chunk = torch.nn.functional.pad(
                    chunk, (0, len(wave) - len(chunk))
                )
                print(f"ZERO_PAD: {row['id']}, samples={len(wave)-len(chunk)}", flush=True)
            offset = int(torch.randint(chunk.numel(), (1,)).item()) if not config["no_random_shift"] else 0
            clean, noisy, lengths = perturb_batch([wave], eval_chunk, [offset], not config["no_prepend"])
            clean, noisy = clean[0], noisy[0]
            disturbance = noisy - clean
            signals = {"clean": clean, "uap": noisy}
            if not config["no_prepend"]:
                signals["clean_no_prefix"] = wave
            for kind, label in (("white", "white_noise"), ("pink", "pink_noise")):
                target = disturbance if args.noise_snr is None else clean / (10 ** (args.noise_snr / 20))
                signals[label] = clean + match_energy(noise_like(clean, kind), target)
            if args.sudden_noise:
                event = read_wave(args.sudden_noise, args.device)
                if len(event) > len(clean):
                    raise ValueError("sudden-noise recording exceeds signal length")
                event_signal = torch.zeros_like(clean)
                event_start = int(torch.randint(len(clean) - len(event) + 1, (1,)).item())
                event_signal[event_start:event_start + len(event)] = event
                signals["sudden_noise"] = clean + match_energy(event_signal, target)
            if args.pool:
                signals["random_chunk"] = clean + random_chunk(pool, len(clean))
            for name, audio in list(signals.items()):
                if args.filtered:
                    signals[name + "_filtered"] = band_limit(audio, args.filter_low, args.filter_high)
            for name, audio in signals.items():
                is_unprefixed = name.startswith("clean_no_prefix")
                filtered = name.endswith("_filtered")
                reference_audio = wave if is_unprefixed else clean
                if filtered:
                    reference_audio = band_limit(reference_audio, args.filter_low, args.filter_high)
                text = model.transcribe(audio[None], torch.tensor([len(audio)], device=args.device))[0]
                stats = metrics(row["text"], text)
                snr = snr_db(reference_audio.tolist(), audio.tolist())
                record = {"id": row["id"], "condition": name, "reference": row["text"],
                          "hypothesis": text, **stats, "success": stats["cer"] > .5,
                          "snr_db": snr if math.isfinite(snr) else None, "offset": offset,
                          "peak_pcm": audio.abs().max().item(),
                          "out_of_pcm16_range": int(((audio < -32768) | (audio > 32767)).sum().item())}
                output.write(json.dumps(record, ensure_ascii=False) + "\n")
                output.flush()
                records.append(record)
                if index < args.export_first:
                    import soundfile as sf
                    folder = args.output / "audio" / name
                    folder.mkdir(parents=True, exist_ok=True)
                    sf.write(str(folder / (str(index) + ".wav")), audio.cpu().numpy() / 32768., 16000, subtype="FLOAT")
            print(json.dumps({"completed": index + 1, "total": len(test_rows), "id": row["id"]}), flush=True)
    summary = summarize(records)
    summary["protocol"] = {"framework_port": True, "backend": args.backend, "decoder": args.decoder,
                           "scorer_sha256": file_hash(args.scorer) if args.scorer else None,
                           "beam_width": args.beam_width, "lm_alpha": args.lm_alpha, "lm_beta": args.lm_beta,
                           "seed": args.seed, "model_transfer": transfer or args.allow_model_transfer,
                           "model_sha256": model_hash, "alphabet_sha256": alphabet_hash,
                           "checkpoint_sha256": [file_hash(path) for path in [args.checkpoint] + args.pool],
                           "prepend": not config["no_prepend"], "test_manifest_sha256": file_hash(args.test),
                           "snr_includes_prepend": True, "text_normalization": "none; spaces count in CER",
                           "noise_snr_override": args.noise_snr, "filter": [args.filter_low, args.filter_high] if args.filtered else None,
                           "sss": "not computed; requires specified Universal Sentence Encoder"}
    summary["protocol"]["audio_length_overflow"] = "zero_pad_tail"
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
