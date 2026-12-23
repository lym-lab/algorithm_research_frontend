"""One-shot inference entry point for a single (method, sample) run.

Kept outside the official repository: it only sets seeds, builds the same
arguments as inference_v2.py, calls convert_voice_v2, and writes metadata.
Experiment-only hooks record whether the AR stage consumed an external target
and save the raw float32 waveform before PCM16 export (which can clip).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _str2bool(value: str) -> bool:
    lowered = value.lower()
    if lowered in ("true", "1", "yes", "y"):
        return True
    if lowered in ("false", "0", "no", "n"):
        return False
    raise argparse.ArgumentTypeError(f"expected a boolean, got {value!r}")


def _optional_bool(value: str | None) -> bool | None:
    if value is None:
        return None
    return _str2bool(value)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the official A095/Seed-VC V2 pipeline once")
    parser.add_argument("--repo", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--ar-target", default=None)
    parser.add_argument("--out", required=True)
    parser.add_argument("--raw-out", default=None)
    parser.add_argument("--meta-out", required=True)
    parser.add_argument("--projection", default="smooth", choices=["global", "token", "smooth"])
    parser.add_argument("--smooth-kernel", type=int, default=21)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--cfg1", type=float, default=1.1)
    parser.add_argument("--cfg2", type=float, default=2.8)
    parser.add_argument("--convert-style", type=_str2bool, default=True)
    parser.add_argument("--anonymization-only", type=_str2bool, default=False)
    # Experiment-only decoupling for the two-stage ablation: None keeps the
    # official coupling (random_voice == anonymization_only); False forces
    # source-derived prompt/style while the AR branch stays target-free.
    parser.add_argument("--stage2-zero-condition", type=_optional_bool, default=None)
    # Experiment-only: disable BigVGAN's final clamp to expose the pre-clamp
    # waveform. True (official) leaves the model's output bounding untouched.
    parser.add_argument("--vocoder-clamp", type=_str2bool, default=True)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--length-adjust", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    return parser.parse_args()


def _float_stats(audio: np.ndarray) -> dict:
    audio = np.asarray(audio, dtype=np.float32)
    absolute = np.abs(audio)
    peak = float(absolute.max()) if absolute.size else 0.0
    rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2))) if audio.size else 0.0
    return {
        "samples": int(audio.size),
        "peak": round(peak, 6),
        "peak_dbfs": round(20 * np.log10(max(peak, 1e-12)), 3),
        "rms_dbfs": round(20 * np.log10(max(rms, 1e-12)), 3),
        "abs_gt1_ratio": round(float(np.mean(absolute > 1.0)), 6),
        "abs_ge0999_ratio": round(float(np.mean(absolute >= 0.999)), 6),
        "abs_gt095_ratio": round(float(np.mean(absolute > 0.95)), 6),
    }


def main() -> int:
    args = parse_args()
    repo = Path(args.repo).resolve()
    source_path = Path(args.source).resolve()
    target_path = Path(args.target).resolve()
    out_path = Path(args.out).resolve()
    meta_path = Path(args.meta_out).resolve()
    raw_path = Path(args.raw_out).resolve() if args.raw_out else out_path.with_suffix(".float.npy")
    ar_target_path = str(Path(args.ar_target).resolve()) if args.ar_target else None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.parent.mkdir(parents=True, exist_ok=True)

    meta = {
        "status": "running",
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "argv": sys.argv,
        "seed": args.seed,
        "device_requested": args.device,
        "cwd": str(repo),
        "python": sys.version,
        "env": {k: os.environ.get(k) for k in (
            "CUDA_VISIBLE_DEVICES", "HF_HOME", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE",
            "OMP_NUM_THREADS", "MKL_NUM_THREADS",
        )},
    }
    started = time.time()
    try:
        if not (repo / "inference_v2.py").exists():
            raise FileNotFoundError(f"inference_v2.py not found under {repo}")

        random.seed(args.seed)

        import soundfile as sf
        import torch

        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)

        os.chdir(repo)
        sys.path.insert(0, str(repo))
        import inference_v2

        actual_device = inference_v2.device.type
        if args.device != "auto" and actual_device != args.device:
            raise RuntimeError(
                f"requested device={args.device} but inference_v2 selected {actual_device}; "
                "set CUDA_VISIBLE_DEVICES appropriately"
            )
        meta.update({
            "device": actual_device,
            "dtype": str(inference_v2.dtype),
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        })

        infer_args = SimpleNamespace(
            source=str(source_path),
            target=str(target_path),
            output=str(out_path.parent),
            diffusion_steps=args.steps,
            length_adjust=args.length_adjust,
            intelligibility_cfg_rate=args.cfg1,
            similarity_cfg_rate=args.cfg2,
            top_p=args.top_p,
            temperature=args.temperature,
            repetition_penalty=args.repetition_penalty,
            convert_style=args.convert_style,
            anonymization_only=args.anonymization_only,
            projection_mode=args.projection,
            smooth_kernel=args.smooth_kernel,
            ar_target_audio_path=ar_target_path,
            ar_checkpoint_path=None,
            cfm_checkpoint_path=None,
            compile=False,
        )

        diagnostics = {"ar_calls": [], "cfm_calls": [], "mel_calls": [], "vocoder_calls": []}
        wrapper = inference_v2.load_v2_models(infer_args)
        inference_v2.vc_wrapper_v2 = wrapper

        def _tensor_stats(tensor) -> dict:
            array = tensor.detach().float().cpu().reshape(-1).numpy()
            absolute = np.abs(array)
            peak = float(absolute.max()) if array.size else 0.0
            rms = float(np.sqrt(np.mean(array.astype(np.float64) ** 2))) if array.size else 0.0
            return {
                "shape": list(tensor.shape),
                "samples": int(array.size),
                "mean": round(float(array.mean()), 6) if array.size else 0.0,
                "std": round(float(array.std()), 6) if array.size else 0.0,
                "peak": round(peak, 6),
                "rms": round(rms, 6),
                "abs_mean": round(float(absolute.mean()), 6) if array.size else 0.0,
                "abs_gt1_ratio": round(float(np.mean(absolute > 1.0)), 6) if array.size else 0.0,
                "abs_gt095_ratio": round(float(np.mean(absolute > 0.95)), 6) if array.size else 0.0,
            }

        def install_vocoder_probes() -> None:
            vocoder = getattr(wrapper, "vocoder", None)
            if vocoder is None or getattr(vocoder, "_a095_probe", False):
                return
            conv_post = getattr(vocoder, "conv_post", None)
            if conv_post is not None:
                def preclamp_hook(module, inputs, output):
                    diagnostics["_vocoder_preclamp"] = _tensor_stats(output)

                conv_post.register_forward_hook(preclamp_hook)
            original_vocoder_forward = vocoder.forward

            def probing_vocoder_forward(mel, *call_args, **call_kwargs):
                call = {
                    "call_index": len(diagnostics["vocoder_calls"]),
                    "mel_frames": int(mel.size(-1)),
                    "mel_stats": _tensor_stats(mel),
                }
                diagnostics["vocoder_calls"].append(call)
                output = original_vocoder_forward(mel, *call_args, **call_kwargs)
                call["preclamp_stats"] = diagnostics.pop("_vocoder_preclamp", None)
                call["output_stats"] = _tensor_stats(output)
                call["use_tanh_at_final"] = bool(getattr(vocoder, "use_tanh_at_final", False))
                call["clamp_enabled"] = bool(getattr(vocoder, "clamp_output", True))
                return output

            vocoder.forward = probing_vocoder_forward
            vocoder._a095_probe = True

        def apply_vocoder_clamp_switch() -> None:
            vocoder = getattr(wrapper, "vocoder", None)
            if vocoder is not None:
                vocoder.clamp_output = bool(args.vocoder_clamp)
                install_vocoder_probes()

        apply_vocoder_clamp_switch()
        original_ensure_vocoder = wrapper._ensure_vocoder

        def ensure_vocoder_with_switch(*call_args, **call_kwargs):
            result = original_ensure_vocoder(*call_args, **call_kwargs)
            apply_vocoder_clamp_switch()
            return result

        wrapper._ensure_vocoder = ensure_vocoder_with_switch

        mel_fn = getattr(wrapper, "mel_fn", None)
        if mel_fn is not None and not getattr(wrapper, "_a095_mel_probe", False):
            def probing_mel_fn(wave, *call_args, **call_kwargs):
                mel = mel_fn(wave, *call_args, **call_kwargs)
                diagnostics["mel_calls"].append({
                    "input_samples": int(wave.size(-1)),
                    "mel_frames": int(mel.size(-1)),
                    "mel_stats": _tensor_stats(mel),
                })
                return mel

            wrapper.mel_fn = probing_mel_fn
            wrapper._a095_mel_probe = True

        ar_module = getattr(wrapper, "ar", None)
        if ar_module is not None:
            original_ar_generate = ar_module.generate

            def recording_ar_generate(cond, ar_target, *call_args, **call_kwargs):
                diagnostics["ar_calls"].append({
                    "condition_tokens": int(cond.size(-1)),
                    "target_tokens": int(ar_target.size(-1)),
                    "uses_external_target": bool(ar_target.size(-1) > 0),
                })
                return original_ar_generate(cond, ar_target, *call_args, **call_kwargs)

            ar_module.generate = recording_ar_generate

        original_cfm_inference = wrapper.cfm.inference

        def recording_cfm_inference(mu, x_lens, prompt, style, n_timesteps=10, **call_kwargs):
            requested_zero = bool(call_kwargs.get("random_voice", False))
            effective_zero = requested_zero
            if args.stage2_zero_condition is not None:
                effective_zero = bool(args.stage2_zero_condition)
                call_kwargs["random_voice"] = effective_zero
            diagnostics["cfm_calls"].append({
                "random_voice_requested": requested_zero,
                "random_voice_effective": effective_zero,
                "zero_condition_override": args.stage2_zero_condition,
                "cfg": list(call_kwargs.get("inference_cfg_rate", [])),
                "projection_mode": call_kwargs.get("projection_mode"),
                "smooth_kernel": call_kwargs.get("smooth_kernel"),
                "mu_frames": int(mu.size(-1)),
                "prompt_frames": int(prompt.size(-1)),
                "prompt_abs_mean": round(float(prompt.detach().float().abs().mean()), 6),
                "style_abs_mean": round(float(style.detach().float().abs().mean()), 6),
            })
            vc_mel = original_cfm_inference(
                mu, x_lens, prompt, style, n_timesteps, **call_kwargs,
            )
            diagnostics["cfm_calls"][-1]["output_mel_stats"] = _tensor_stats(vc_mel)
            return vc_mel

        wrapper.cfm.inference = recording_cfm_inference

        result = inference_v2.convert_voice_v2(infer_args.source, infer_args.target, infer_args)
        if result is None:
            raise RuntimeError("convert_voice_v2 returned None")
        sample_rate, audio = result
        audio = np.asarray(audio, dtype=np.float32)
        np.save(raw_path, audio)
        raw_digest = hashlib.sha256(audio.tobytes()).hexdigest()
        raw_stats = _float_stats(audio)
        sf.write(out_path, audio, sample_rate, subtype="PCM_16")
        decoded, _ = sf.read(out_path, dtype="float32", always_2d=False)
        pcm_stats = _float_stats(np.asarray(decoded, dtype=np.float32))
        duration = len(audio) / sample_rate

        ar_target_used = any(call["uses_external_target"] for call in diagnostics["ar_calls"])
        cfm_zero = any(call["random_voice_effective"] for call in diagnostics["cfm_calls"])
        preclamp_peaks = [
            call["preclamp_stats"]["peak"]
            for call in diagnostics["vocoder_calls"]
            if call.get("preclamp_stats")
        ]
        mel_peaks = [
            call["output_mel_stats"]["peak"]
            for call in diagnostics["cfm_calls"]
            if call.get("output_mel_stats")
        ]
        meta.update({
            "status": "ok",
            "output": str(out_path),
            "output_sha256": _sha256(out_path),
            "raw_output": str(raw_path),
            "raw_sha256": raw_digest,
            "sample_rate": int(sample_rate),
            "duration_sec": round(float(duration), 3),
            "inference_seconds": round(time.time() - started, 3),
            "raw_stats": raw_stats,
            "pcm16_stats": pcm_stats,
            "diagnostics": {
                **diagnostics,
                "ar_generate_calls": len(diagnostics["ar_calls"]),
                "ar_target_used": ar_target_used,
                "cfm_call_count": len(diagnostics["cfm_calls"]),
                "cfm_zero_condition_effective": cfm_zero,
                "vocoder_call_count": len(diagnostics["vocoder_calls"]),
                "vocoder_preclamp_peak_max": round(max(preclamp_peaks), 6) if preclamp_peaks else None,
                "cfm_output_mel_peak_max": round(max(mel_peaks), 6) if mel_peaks else None,
                "vocoder_clamp": bool(args.vocoder_clamp),
            },
            "effective": {
                "target": infer_args.target,
                "ar_target": infer_args.ar_target_audio_path,
                "projection": args.projection,
                "smooth_kernel": args.smooth_kernel,
                "steps": args.steps,
                "cfg1": args.cfg1,
                "cfg2": args.cfg2,
                "convert_style": args.convert_style,
                "anonymization_only": args.anonymization_only,
                "stage2_zero_condition": args.stage2_zero_condition,
                "vocoder_clamp": args.vocoder_clamp,
            },
        })
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2))
        print(
            f"A095_DEVICE={actual_device} A095_DTYPE={inference_v2.dtype} "
            f"A095_AR_CALLS={len(diagnostics['ar_calls'])} "
            f"A095_AR_TARGET_USED={ar_target_used} A095_OUTPUT={out_path}"
        )
        return 0
    except Exception as exc:
        meta.update({
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
            "inference_seconds": round(time.time() - started, 3),
        })
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2))
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())