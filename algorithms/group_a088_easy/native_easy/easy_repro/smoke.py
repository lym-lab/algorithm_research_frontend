import json
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import soundfile as sf
import torch

from .data import fingerprint, read_audio, read_manifest, write_manifest
from .inference import build_pool, render_manifest, vpc_export
from .model import HOP, RATE
from .teachers import cache_features, fit_kmeans
from .training import ROOT, train


def stand_in_features(rows, cache):
    cache.mkdir()
    rng = np.random.default_rng(2025)
    for row in rows:
        samples = len(read_audio(row["audio"]))
        frames = (samples + HOP - 1) // HOP
        np.savez_compressed(cache / f"{row['id']}.npz", samples=samples,
                            semantic=rng.integers(0, 4, size=frames, dtype=np.uint16),
                            emotion=rng.normal(size=(frames, 8)).astype(np.float16))
    metadata = {"manifest": fingerprint(rows), "tokens": 4, "emotion_dim": 8, "stand_in": True}
    (cache / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")


def smoke(args):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device(args.device)
    if device.type not in {"cpu", "cuda"}:
        raise SystemExit("Smoke test supports --device cpu or --device cuda:N.")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit(f"CUDA is unavailable in this environment (PyTorch {torch.__version__}). "
                             "Use a machine with an NVIDIA GPU, driver and CUDA-enabled PyTorch.")
        torch.cuda.set_device(device if device.index is not None else torch.cuda.current_device())
        device = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    device_name = str(device)
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    samples = (ROOT / "sources/emotion2vec/scripts/test.wav",
               ROOT / "sources/SpeechTokenizer/samples/example_input.wav")
    rows = []
    for index, sample in enumerate(samples):
        path = root / f"input-{index}.wav"
        sf.write(path, read_audio(sample)[:RATE], RATE, subtype="PCM_16")
        rows.append({"audio": str(path), "id": f"sample-{index}", "speaker": str(index)})
    manifest = root / "manifest.jsonl"
    write_manifest(manifest, rows)
    cache = root / "features"
    if args.teachers:
        wavlm = ROOT / "checkpoints/wavlm-base"
        centers = root / "centers.npy"
        fit_kmeans(SimpleNamespace(manifest=manifest, wavlm=wavlm, output=centers, clusters=4, max_frames=64,
                                  frames_per_utterance=32, seed=2025, device=device_name))
        cache_features(SimpleNamespace(manifest=manifest, wavlm=wavlm, output=cache, centers=centers,
                                       emotion2vec=ROOT / "checkpoints/emotion2vec-base", device=device_name))
    else:
        stand_in_features(read_manifest(manifest), cache)
    if args.paper_model:
        config = json.loads((ROOT / "configs/paper.json").read_text(encoding="utf-8"))
        config["batch_size"] = 1
    else:
        config = {"model": {"channels": 16, "width": 4, "quantizers": 8, "codebook_size": 16,
                            "attention_layers": 1, "speaker_blocks": 1},
                  "segment_samples": 640, "batch_size": 2}
    config.update(steps=1, adv=float(args.gan), checkpoint_every=1, log_every=1)
    config_file = root / "config.json"
    config_file.write_text(json.dumps(config, indent=2), encoding="utf-8")
    run = SimpleNamespace(manifest=manifest, features=cache, output=root / "training", config=config_file,
                          resume=None, device=device_name, workers=0)
    train(run)
    run.resume = run.output / "latest.pt"
    config["steps"] = 2
    config_file.write_text(json.dumps(config, indent=2), encoding="utf-8")
    train(run)
    pool = root / "pool.pt"
    generator = run.output / "generator.pt"
    build_pool(SimpleNamespace(manifest=manifest, checkpoint=generator, output=pool, per_speaker=1,
                               seed=2025, device=device_name))
    options = dict(manifest=manifest, checkpoint=generator, pool=pool, identity="anon", quantizers="all",
                   seed=2025, alpha=0.5, pool_size=1, gaussian_std=1.0, device=device_name)
    render_manifest(SimpleNamespace(output=root / "anonymized", **options))
    source = root / "data/libri_dev_trials_f"
    source.mkdir(parents=True)
    (source / "wav.scp").write_text("".join(f"{row['id']} {row['audio']}\n" for row in rows), encoding="utf-8")
    (source / "utt2spk").write_text("".join(f"{row['id']} {row['speaker']}\n" for row in rows), encoding="utf-8")
    vpc_options = SimpleNamespace(vpc=root, data=root / "data", dataset=[source.name], suffix="_easy", **options)
    vpc_export(vpc_options)
    original = root / "anonymized/sample-0.wav"
    for row in rows:
        path = root / "anonymized" / f"{row['id']}.wav"
        info = sf.info(path)
        if (info.samplerate, info.channels, info.subtype, info.frames) != (RATE, 1, "PCM_16", len(read_audio(row["audio"]))):
            raise RuntimeError(f"Invalid render: {path}")
    first = original.read_bytes()
    render_manifest(SimpleNamespace(output=root / "anonymized", **options))
    if original.read_bytes() != first:
        raise RuntimeError("Same privacy seed did not reproduce identical audio")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    report = {"device": device_name, "pytorch": torch.__version__, "paper_model": args.paper_model,
              "teachers": args.teachers, "gan": args.gan, "batch_size": config["batch_size"],
              "segment_samples": config["segment_samples"], "steps": config["steps"],
              "wall_seconds": round(perf_counter() - started, 3)}
    if device.type == "cuda":
        report.update(gpu=torch.cuda.get_device_name(device),
                      device_memory_bytes=torch.cuda.get_device_properties(device).total_memory,
                      peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device),
                      peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(device))
    (root / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))
    print(f"Smoke check passed: {root}")
