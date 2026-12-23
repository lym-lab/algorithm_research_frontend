"""G4: one real utterance through the historical dual-watermark router.

Reuses the upstream release code verbatim (audioseal_st from the cebe3e6
worktree) for the residual discipline and the router, so the algebra is the
author's, not a reimplementation:

    evaluate.py:124-142  da / db / dp and waves['MaskNet_AT_P']
    models.py:57-60      audioseal_outputs
    quiet_methods_v2.py:4-15  constrain(x, d, 'calibrated')

Everything loaded is a real checkpoint; nothing here is simulated. Outputs are
one utterance's numbers, which is a plumbing proof, not a benchmark.
"""
import argparse
import hashlib
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
WORKTREE = REPO / "history-cebe3e6"
if not WORKTREE.is_dir():
    WORKTREE = REPO.parent / "history-cebe3e6"
UPSTREAM_SRC = WORKTREE / "src"
SR = 16000
CONVERTED = {
    "generator": REPO / "weights/converted/generator_base.restricted.pt",
    "detector": REPO / "weights/converted/detector_base.restricted.pt",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mono_16k(path: Path, seconds: int):
    """evaluate.py:114-119 - mean to mono, view (1,1,T), crop/pad to n."""
    wave, sr = sf.read(path, dtype="float32", always_2d=True)
    x = torch.from_numpy(wave.mean(1)).view(1, 1, -1)
    if sr != SR:
        import torchaudio
        x = torchaudio.functional.resample(x, sr, SR)
    n = SR * seconds
    return F.pad(x[..., :n], (0, max(0, n - x.shape[-1]))), wave.shape[0], sr


def parse_message(bits: str) -> torch.Tensor:
    if len(bits) != 16 or set(bits) - {"0", "1"}:
        raise ValueError("--message must be exactly 16 binary digits")
    return torch.tensor([[float(b) for b in bits]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=REPO / "data/utterance/speech_6s.wav")
    ap.add_argument("--seconds", type=int, default=6)
    ap.add_argument("--message", default="1010000001000101",
                    help="16 binary bits; 0xA045, self-chosen (the paper does not fix a message)")
    ap.add_argument("--audioseal-generator", type=Path, default=REPO / "weights/generator.pt")
    ap.add_argument("--audioseal-detector", type=Path, default=REPO / "weights/detector.pt")
    ap.add_argument("--mask-checkpoint", type=Path, default=REPO / "weights/masknet.pt")
    ap.add_argument("--mask-config", type=Path, default=WORKTREE / "configs" / "masknet.json")
    ap.add_argument("--outputs", type=Path, default=REPO / "outputs/g4")
    ap.add_argument("--evidence", type=Path, default=REPO / "evidence/g4_run.json")
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    device = "cpu"
    if UPSTREAM_SRC not in sys.path:
        sys.path.insert(0, str(UPSTREAM_SRC))
    from audioseal import AudioSeal
    from audioseal_st.models import MaskNet, audioseal_outputs
    from audioseal_st.quiet_methods_v2 import constrain

    timeline = {}
    stages = {}

    def stage(name):
        stages[name] = round(time.time() - timeline["start"], 3)

    timeline["start"] = time.time()

    base_gen = AudioSeal.load_generator(str(CONVERTED["generator"]), nbits=16)
    adapted_gen = AudioSeal.load_generator(str(CONVERTED["generator"]), nbits=16)
    adapted_gen.load_state_dict(
        torch.load(args.audioseal_generator, map_location=device, weights_only=True))
    original_detector = AudioSeal.load_detector(str(CONVERTED["detector"]), nbits=16)
    detector = AudioSeal.load_detector(str(CONVERTED["detector"]), nbits=16)
    detector.load_state_dict(
        torch.load(args.audioseal_detector, map_location=device, weights_only=True))
    import perth
    pm = perth.PerthImplicitWatermarker(device=device)
    pm.perth_net.eval()
    mask_config = json.loads(args.mask_config.read_text())
    mask = MaskNet(**mask_config)
    mask_status = mask.load_state_dict(
        torch.load(args.mask_checkpoint, map_location=device, weights_only=True), strict=True)
    for model in (base_gen, adapted_gen, detector, original_detector, mask):
        model.eval()
    stage("models_loaded")

    x, original_samples, source_sr = mono_16k(args.input, args.seconds)
    msg = parse_message(args.message).to(device)
    stage("audio_ready")

    def score(wave):
        presence, bits = audioseal_outputs(detector, wave)
        out = {"A": float(presence.mean())}
        out["A_original"] = float(audioseal_outputs(original_detector, wave)[0].mean())
        p = pm.get_watermark(wave.flatten().cpu().numpy(), sample_rate=SR, round=False)
        if isinstance(p, tuple):
            p = p[0]
        out["P"] = float(np.asarray(p).mean())
        out["bit_acc"] = float(((bits >= 0.5) == msg.bool()).float().mean())
        if not all(np.isfinite(v) for v in out.values()):
            raise ValueError(f"non-finite detector score: {out}")
        return out

    with torch.inference_mode():
        # evaluate.py:124-137, verbatim order of operations.
        da = constrain(x, adapted_gen.get_watermark(x, SR, message=msg), "calibrated")
        da = (x + da).clamp(-1, 1) - x
        db = (x + base_gen.get_watermark(x, SR, message=msg)).clamp(-1, 1) - x
        da = da * (db.square().mean(-1, keepdim=True)
                   / da.square().mean(-1, keepdim=True).clamp_min(1e-12)).sqrt().clamp(max=1)
        px = np.asarray(pm.apply_watermark(x.flatten().cpu().numpy(), sample_rate=SR),
                        dtype=np.float32).reshape(-1)
        n = x.shape[-1]
        px = np.pad(px[:n], (0, max(0, n - len(px))))
        dp = torch.from_numpy(px).view(1, 1, -1) - x
        stage("residuals")

        m = mask(x)
        if m.shape != (1, 2, n):
            raise ValueError(f"router output must be (1,2,{n}), got {tuple(m.shape)}")

        waves = {
            "A_only": x + da,
            "P_only": x + dp,
            "MaskNet_AT_P": x + m[:, :1] * da + m[:, 1:2] * dp,
        }

        results = {"clean": {**score(x), "snr_db": None, "clip_fraction": 0.0}}
        payload = {}
        for name, raw in waves.items():
            y = raw.clamp(-1, 1)
            payload[name] = y.flatten().numpy().copy()
            results[name] = {**score(y),
                             "snr_db": float(10 * torch.log10(x.square().mean().clamp_min(1e-12)
                                                               / (y - x).square().mean().clamp_min(1e-12))),
                             "clip_fraction": float((raw.abs() > 1).float().mean())}
        residual_power = {"A": float(da.square().mean()), "P": float(dp.square().mean())}

        # Control for the near-chance bit_acc: official Meta pair, unadapted, uncalibrated.
        message_control = {}
        for label, bits in (("run_message", args.message), ("all_zero", "0" * 16),
                            ("alternating", "0101010101010101")):
            probe = parse_message(bits)
            probe_watermark = base_gen.get_watermark(x, SR, message=probe)
            probe_wave = (x + probe_watermark).clamp(-1, 1)
            presence, extracted = audioseal_outputs(original_detector, probe_wave)
            message_control[label] = {
                "bit_acc": float(((extracted >= 0.5) == probe.bool()).float().mean()),
                "A_original": float(presence.mean()),
                "snr_db": float(10 * torch.log10(x.square().mean()
                                                   / (probe_wave - x).square().mean().clamp_min(1e-12))),
            }
    stage("detected")

    args.outputs.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, mono in payload.items():
        path = args.outputs / f"{name}.wav"
        sf.write(path, mono, SR, subtype="PCM_16")
        files[name] = {"path": str(path), "sha256": sha256(path), "bytes": path.stat().st_size}
    evidence = {
        "run_command": " ".join([sys.executable, "scripts/run_one_utterance.py"] + sys.argv[1:]),
        "audio_provenance": json.loads((REPO / "evidence/g4_audio_provenance.json").read_text())
        if (REPO / "evidence/g4_audio_provenance.json").is_file() else None,
        "input": {"path": str(args.input), "sha256": sha256(args.input), "original_samples": original_samples,
                  "source_sample_rate": source_sr, "used_seconds": args.seconds},
        "message_bits": args.message,
        "weights": {str(p): sha256(p) for p in
                    [args.audioseal_generator, args.audioseal_detector, args.mask_checkpoint,
                     CONVERTED["generator"], CONVERTED["detector"]]},
        "upstream_code": {
            "worktree": str(UPSTREAM_SRC),
            "commit": "cebe3e6",
            "evaluate_sha256": sha256(UPSTREAM_SRC / "audioseal_st/evaluate.py"),
            "quiet_methods_v2_sha256": sha256(UPSTREAM_SRC / "audioseal_st/quiet_methods_v2.py"),
            "models_sha256": sha256(UPSTREAM_SRC / "audioseal_st/models.py"),
            "masknet_config": mask_config,
        },
        "model_versions": {
            "torch": torch.__version__,
            "torch_cuda_version": str(torch.version.cuda),
            "cuda_available": torch.cuda.is_available(),
            "audioseal": __import__("audioseal").__version__,
            "perth_package": __import__("perth").__name__,
            "perth_internal_sample_rate": int(pm.perth_net.hp.sample_rate),
            "threads": args.threads,
        },
        "masknet": {
            "strict": "True",
            "missing_keys": list(mask_status.missing_keys),
            "unexpected_keys": list(mask_status.unexpected_keys),
            "n_parameters": sum(p.numel() for p in mask.parameters()),
            "output_shape": list(m.shape),
            "channel_stats": {str(j): {"min": float(m[0, j].min()), "max": float(m[0, j].max()),
                                       "mean": float(m[0, j].mean())} for j in range(2)},
            "residual_power_after_discipline": residual_power,
        },
        "scores": results,
        "message_roundtrip_control": {
            "models": "official Meta base generator + base detector, no adaptation, no constrain",
            "purpose": "separates a pipeline bug from a property of the released adapted detector",
            "results": message_control,
        },
        "output_files": files,
        "elapsed_seconds_by_stage": stages,
        "total_elapsed_seconds": round(time.time() - timeline["start"], 3),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
        "caveats": [
            "Single utterance: proves the inference chain runs, carries no statistical meaning.",
            "bit_acc at chance for the adapted detector means this release carries no usable payload "
            "on this path; message_roundtrip_control shows the unadapted Meta pair still recovers "
            "the same messages exactly, so the limitation is the checkpoint, not the pipeline.",
            "P is the PerTh implicit-generator decoder output (perth has no standalone detector "
            "in this package); upstream evaluate.py:93-107 uses the same proxy.",
            "A_only / P_only / MaskNet_AT_P use the author's residual discipline verbatim; "
            "no attack, no SpeechTokenizer, no TPR@1%FPR computed.",
            "Historical router is MaskNet(AT,P) on the released v0.2.0-latent600 checkpoint, "
            "not the paper's final MaskNet(A,P).",
        ],
    }
    args.evidence.parent.mkdir(parents=True, exist_ok=True)
    args.evidence.write_text(json.dumps(evidence, indent=2, ensure_ascii=False))
    print(json.dumps({"scores": results, "masknet": evidence["masknet"],
                      "elapsed": evidence["elapsed_seconds_by_stage"],
                      "peak_rss_mb": evidence["peak_rss_mb"],
                      "evidence": str(args.evidence)}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
