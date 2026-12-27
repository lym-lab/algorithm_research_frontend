"""按目标说话人映射批量合成匿名语音。"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from n019.audio import (collapse_consecutive, expand_units, sanitize_predicted_durations,
                        round_durations_with_residual, save_audio)
from n019.duration import load_duration_checkpoint
from n019.manifest import iter_jsonl, utterance_id, speaker_id, safe_filename, sha256_file
from n019.vocoder import load_generator


def index(path, key):
    rows = {}
    for row in iter_jsonl(path):
        name = key(row)
        if name in rows:
            raise ValueError(f"Duplicate {name} in {path}")
        rows[name] = row
    if not rows:
        raise ValueError(f"Empty manifest {path}")
    return rows


def bank(path, kind):
    with np.load(path, allow_pickle=False) as data:
        result = {k: torch.from_numpy(data[k]).float().flatten() for k in data.files}
    width = {"nt": 250, "ecapa": 192}[kind]
    if not result or any(x.numel() != width or not x.isfinite().all() for x in result.values()):
        raise ValueError(f"Invalid {kind} bank")
    return result


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source-manifest", "unit-records", "target-map", "vocoder", "vocoder-embeddings", "out-dir"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--vocoder-type", choices=("nt","ecapa"), required=True)
    p.add_argument("--duration-mode", choices=("orig","pred","nt","ecapa"), required=True)
    p.add_argument("--duration-model", type=Path)
    p.add_argument("--duration-embeddings", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    mode = args.duration_mode
    if (mode != "orig") != bool(args.duration_model) or (mode in ("nt","ecapa")) != bool(args.duration_embeddings):
        p.error("Duration model or bank does not match duration mode")
    device = torch.device(args.device)
    src = index(args.source_manifest, utterance_id)
    codes = index(args.unit_records, utterance_id)
    targets = index(args.target_map, lambda row: row["source_id"])
    if src.keys() != codes.keys() or src.keys() != targets.keys():
        raise ValueError("Source, unit and target IDs must match")
    voice = bank(args.vocoder_embeddings, args.vocoder_type)
    generator, ck = load_generator(args.vocoder, device)
    if ck["config"]["speaker_dim"] != next(iter(voice.values())).numel():
        raise ValueError("Vocoder and target dimensions disagree")
    if args.duration_model:
        predictor, _ = load_duration_checkpoint(args.duration_model, device=device)
    rhythm = bank(args.duration_embeddings, mode) if args.duration_embeddings else {}
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    pin = out / "recipe.json"
    recipe = {k:sha256_file(v) if isinstance(v,Path) else v for k,v in vars(args).items()
              if k not in ("resume","out_dir","device")}
    if pin.exists():
        if not args.resume or json.loads(pin.read_text()) != recipe:
            raise ValueError("Use a fresh output directory for changed inputs")
    elif any(out.iterdir()):
        raise ValueError("Untracked data in output directory")
    else:
        pin.write_text(json.dumps(recipe, indent=2))
    temp = out / "anon.partial.jsonl"
    with temp.open("w", encoding="utf-8") as fp:
        for key, row in src.items():
            target = targets[key]
            person = target["target_speaker"]
            if target["source_speaker"] != speaker_id(row) or person not in voice:
                raise ValueError(f"Invalid mapping for {key}")
            wav = out / safe_filename(key, ".wav")
            if not (args.resume and wav.is_file()):
                seq = torch.from_numpy(np.load(codes[key]["codes_path"]).astype(np.int64))
                if seq.ndim != 1 or not seq.numel() or seq.min() < 0 or seq.max() >= 200:
                    raise ValueError(f"Invalid units for {key}")
                units, durations = collapse_consecutive(seq)
                if mode != "orig":
                    condition = rhythm[person][None].to(device) if rhythm else None
                    raw = predictor(units[None].to(device), condition)[0].cpu()
                    durations = round_durations_with_residual(
                        sanitize_predicted_durations(raw)[0], minimum_one=True)
                expanded = expand_units(units, durations)[None].to(device)
                audio = generator(expanded, voice[person][None].to(device))[0,0].cpu()
                if not torch.isfinite(audio).all() or audio.numel() != expanded.size(1)*320:
                    raise ValueError(f"Invalid waveform for {key}")
                partial = wav.with_suffix(".partial.wav")
                save_audio(partial, audio)
                partial.replace(wav)
            fp.write(json.dumps(dict(id=key, audio=str(wav), speaker=speaker_id(row),
                                     target_speaker=person, duration_mode=mode, vocoder_type=args.vocoder_type))+"\n")
    temp.replace(out / "anon.jsonl")


if __name__ == "__main__":
    main()
