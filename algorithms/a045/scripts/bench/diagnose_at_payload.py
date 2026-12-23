#!/usr/bin/env python3
"""Read-only diagnosis of the A_T payload failure.

Questions:
  1. Does the adapted generator encode the requested 16-bit message, or does
     it emit a message-independent watermark?
  2. Is the failure in the detector, the message embedding, or the decoder?
  3. Does `constrain(..., "calibrated")` / the power cap change the answer?

The experiment builds a message x source x detector matrix on real clips and a
4-way generator component swap (base/adapted message processor x base/adapted
decoder).  No weight is modified and no threshold is applied.  This is a
diagnostic, not a reproduction of the paper's payload results.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

import common as C  # noqa: E402
import run_smoke  # noqa: E402
from audioseal_st.models import audioseal_outputs  # noqa: E402

DEFAULT_IDS = ["test:5694-64029-0028", "test:6241-66616-0010"]
DEFAULT_OUT = REPO / "evidence/bench/diagnostics/at_payload.json"

MESSAGES = {
    "message": C.MESSAGE,
    "reverse": C.MESSAGE[::-1],
    "inverted": "".join("1" if b == "0" else "0" for b in C.MESSAGE),
    "all_zero": "0" * 16,
    "all_one": "1" * 16,
    "alt_01": "01" * 8,
    "alt_10": "10" * 8,
    "fixed_random": "1100101011010010",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def bits_of(prob: torch.Tensor) -> str:
    return "".join("1" if v >= 0.5 else "0" for v in prob.flatten().tolist())


def hamming(a: str, b: str) -> int:
    return sum(x != y for x, y in zip(a, b))


def waveform_sha(wave: torch.Tensor) -> str:
    return hashlib.sha256(
        wave.detach().cpu().numpy().astype("<f4", copy=False).tobytes()).hexdigest()


@torch.inference_mode()
def score_detector(det: torch.nn.Module, wave: torch.Tensor, msg: torch.Tensor) -> dict:
    presence, prob = audioseal_outputs(det, wave)
    p = presence.flatten()
    bits = bits_of(prob)
    target = "".join(str(int(v)) for v in msg.flatten().tolist())
    return {
        "presence": round(float(p.mean()), 6),
        "presence_min": round(float(p.min()), 6),
        "presence_max": round(float(p.max()), 6),
        "windows": int(p.numel()),
        "bits": bits,
        "bit_acc": round(1.0 - hamming(bits, target) / 16.0, 6),
        "bit_error_rate": round(hamming(bits, target) / 16.0, 6),
        "exact": bits == target,
        "bit_probs": [round(float(v), 5) for v in prob.flatten().tolist()],
    }


def vector_stats(a: torch.Tensor, b: torch.Tensor) -> dict:
    a = a.float()
    b = b.float()
    diff = b - a
    na = float(a.square().sum().sqrt())
    nb = float(b.square().sum().sqrt())
    nd = float(diff.square().sum().sqrt())
    cosine = float((a * b).sum() / max(na * nb, 1e-30))
    return {
        "norm_a": na,
        "norm_b": nb,
        "diff_norm": nd,
        "relative_diff": nd / max(na, 1e-30),
        "cosine": cosine,
        "max_abs_diff": float(diff.abs().max()),
    }


def module_diff(base: torch.nn.Module, adapted: torch.nn.Module) -> dict:
    sa, sb = base.state_dict(), adapted.state_dict()
    if list(sa) != list(sb):
        return {"keys_match": False, "base_keys": list(sa), "adapted_keys": list(sb)}
    total_a = total_b = total_d = 0.0
    max_abs = 0.0
    per_key = {}
    for key in sa:
        a, b = sa[key].float(), sb[key].float()
        if a.shape != b.shape:
            per_key[key] = {"shape_mismatch": [list(a.shape), list(b.shape)]}
            continue
        d = b - a
        total_a += float(a.square().sum())
        total_b += float(b.square().sum())
        total_d += float(d.square().sum())
        max_abs = max(max_abs, float(d.abs().max()))
        if key.startswith("msg_processor"):
            per_key[key] = {
                "shape": list(a.shape),
                "base_norm": float(a.square().sum().sqrt()),
                "adapted_norm": float(b.square().sum().sqrt()),
                "diff_norm": float(d.square().sum().sqrt()),
                "max_abs_diff": float(d.abs().max()),
            }
    na, nb, nd = math.sqrt(total_a), math.sqrt(total_b), math.sqrt(total_d)
    return {
        "keys_match": True,
        "base_norm": na,
        "adapted_norm": nb,
        "diff_norm": nd,
        "relative_diff": nd / max(na, 1e-30),
        "cosine": float(sum((sa[k].float() * sb[k].float()).sum() for k in sa)
                        / max(na * nb, 1e-30)),
        "max_abs_diff": max_abs,
        "per_key_msg_processor": per_key,
    }


class Composer(torch.nn.Module):
    """Inference-only generator assembled from existing submodules (shared refs)."""

    def __init__(self, encoder, msg_processor, decoder):
        super().__init__()
        self.encoder = encoder
        self.msg_processor = msg_processor
        self.decoder = decoder

    def forward(self, x: torch.Tensor, msg: torch.Tensor) -> torch.Tensor:
        hidden = self.encoder(x)
        hidden = self.msg_processor(hidden, msg)
        return self.decoder(hidden)[..., : x.shape[-1]]


def pair_summary(values: list[torch.Tensor]) -> dict:
    if len(values) < 2:
        return {"mean_rel_l2": None}
    rel = []
    for i in range(len(values)):
        for j in range(i + 1, len(values)):
            a, b = values[i], values[j]
            denom = max((a.square().mean() + b.square().mean()).sqrt().item() / math.sqrt(2), 1e-30)
            rel.append(float((a - b).square().mean().sqrt()) / denom)
    return {"mean_rel_l2": round(float(np.mean(rel)), 6),
            "min_rel_l2": round(float(np.min(rel)), 6),
            "max_rel_l2": round(float(np.max(rel)), 6)}


def summarize_scores(rows: list[dict], det_key: str) -> dict:
    """rows: one per message, each with det_key -> score dict."""
    patterns = [r[det_key]["bits"] for r in rows]
    accs = [r[det_key]["bit_acc"] for r in rows]
    exact = [r[det_key]["exact"] for r in rows]
    pres = [r[det_key]["presence"] for r in rows]
    varying = []
    for pos in range(16):
        vals = {p[pos] for p in patterns}
        if len(vals) > 1:
            varying.append(pos)
    pair_hamming = []
    for i in range(len(patterns)):
        for j in range(i + 1, len(patterns)):
            pair_hamming.append(hamming(patterns[i], patterns[j]))
    return {
        "unique_patterns": len(set(patterns)),
        "patterns": patterns,
        "mean_bit_acc": round(float(np.mean(accs)), 6),
        "min_bit_acc": round(float(np.min(accs)), 6),
        "max_bit_acc": round(float(np.max(accs)), 6),
        "exact_match_count": int(sum(exact)),
        "presence_min": round(float(np.min(pres)), 6),
        "presence_max": round(float(np.max(pres)), 6),
        "varying_bit_positions": varying,
        "mean_pairwise_hamming": round(float(np.mean(pair_hamming)), 4) if pair_hamming else 0.0,
    }


def run_clip(models: C.Models, sample: dict, threads: int) -> dict:
    x = C.load_wave(Path(sample["wav_path"]))
    n = x.shape[-1]
    hidden = models.base_gen.encoder(x)

    composers = {
        "base_enc+base_msg+base_dec": Composer(
            models.base_gen.encoder, models.base_gen.msg_processor,
            models.base_gen.decoder),
        "base_enc+adapted_msg+base_dec": Composer(
            models.base_gen.encoder, models.adapted_gen.msg_processor,
            models.base_gen.decoder),
        "base_enc+base_msg+adapted_dec": Composer(
            models.base_gen.encoder, models.base_gen.msg_processor,
            models.adapted_gen.decoder),
        "base_enc+adapted_msg+adapted_dec": Composer(
            models.base_gen.encoder, models.adapted_gen.msg_processor,
            models.adapted_gen.decoder),
    }

    matrix = {source: {det: [] for det in ("base_det", "adapted_det")}
              for source in ("base", "at_raw", "at_constrained", "at_capped")}
    residuals = {source: [] for source in matrix}
    composer_rows = {name: {"base_det": [], "adapted_det": []} for name in composers}
    composer_sensitivity = {name: [] for name in composers}
    embedding_sensitivity = {"base_msg": [], "adapted_msg": []}
    decoder_control = {"base_dec": [], "adapted_dec": []}

    for label, message in MESSAGES.items():
        msg = C.message_tensor(message)
        t0 = time.time()
        wm_base = models.base_gen.get_watermark(x, C.SR, message=msg)
        wm_adapt = models.adapted_gen.get_watermark(x, C.SR, message=msg)
        db = (x + wm_base).clamp(-1, 1) - x
        dc_raw = C.constrain(x, wm_adapt, "calibrated")
        dc_wave = (x + dc_raw).clamp(-1, 1)
        dc = dc_wave - x
        cap = (db.square().mean(-1, keepdim=True)
               / dc.square().mean(-1, keepdim=True).clamp_min(1e-12)).sqrt().clamp(max=1)
        da = dc * cap
        da_wave = (x + da).clamp(-1, 1)
        da = da_wave - x
        at_raw_wave = (x + wm_adapt).clamp(-1, 1)

        sources = {
            "base": ((x + db).clamp(-1, 1), db, {"cap_scale": 1.0}),
            "at_raw": (at_raw_wave, at_raw_wave - x, {"cap_scale": None}),
            "at_constrained": (dc_wave, dc, {"cap_scale": None}),
            "at_capped": (da_wave, da, {"cap_scale": float(cap.detach())}),
        }
        for source, (wave, residual, meta) in sources.items():
            residuals[source].append(residual.detach().cpu())
            rec = {
                "label": label,
                "requested": message,
                "waveform_sha256": waveform_sha(wave),
                "residual_rms": round(float(residual.square().mean().sqrt()), 8),
                "residual_power": round(float(residual.square().mean()), 10),
                "waveform_peak": round(float(wave.abs().max()), 6),
                **meta,
            }
            for det_name, det in (("base_det", models.base_det),
                                  ("adapted_det", models.adapted_det)):
                rec[det_name] = score_detector(det, wave, msg)
            matrix[source]["base_det"].append({**rec, "source": source})
            matrix[source]["adapted_det"].append({**rec, "source": source})

        # Component swap: raw generator output, no constrain, to isolate the
        # message path. The base encoder is shared because its weights are
        # identical in both checkpoints (verified by module_diff).
        for name, composer in composers.items():
            wm = composer(x, msg)
            wave = (x + wm).clamp(-1, 1)
            rec = {
                "label": label,
                "requested": message,
                "waveform_sha256": waveform_sha(wave),
                "waveform_rms": round(float(wm.square().mean().sqrt()), 8),
            }
            for det_name, det in (("base_det", models.base_det),
                                  ("adapted_det", models.adapted_det)):
                rec[det_name] = score_detector(det, wave, msg)
            composer_rows[name]["base_det"].append(rec)
            composer_rows[name]["adapted_det"].append(rec)

        # Factorial message sensitivity: same encoder hidden, exchange only the
        # message processor and decoder. Zero-message output is the reference.
        msg_zero = C.message_tensor("0" * 16)
        for proc_name, proc in (("base_msg", models.base_gen.msg_processor),
                                ("adapted_msg", models.adapted_gen.msg_processor)):
            h0 = proc(hidden, msg_zero)
            hm = proc(hidden, msg)
            emb_delta = (hm - h0)
            emb_rms = float(emb_delta.square().mean().sqrt())
            embedding_sensitivity[proc_name].append({
                "label": label,
                "emb_delta_rms": round(emb_rms, 8),
                "emb_delta_norm": round(float(emb_delta.square().sum().sqrt()), 8),
            })
            for dec_name, dec in (("base_dec", models.base_gen.decoder),
                                  ("adapted_dec", models.adapted_gen.decoder)):
                o0 = dec(h0)[..., :n]
                om = dec(hm)[..., :n]
                out_delta = om - o0
                out_rms = float(out_delta.square().mean().sqrt())
                gain = out_rms / max(emb_rms, 1e-30)
                composer_sensitivity[f"base_enc+{proc_name}+{dec_name}"].append({
                    "label": label,
                    "emb_delta_rms": round(emb_rms, 8),
                    "out_delta_rms": round(out_rms, 8),
                    "gain": round(gain, 8),
                })
                # Random perturbation with the same RMS, to separate
                # message-selective suppression from a dead decoder.
                g = torch.Generator().manual_seed(20261121 + len(decoder_control[dec_name]))
                rand = torch.randn(emb_delta.shape, generator=g)
                rand = rand * (emb_rms / rand.square().mean().sqrt().clamp_min(1e-30))
                orand = dec(h0 + rand)[..., :n]
                rand_rms = float((orand - o0).square().mean().sqrt())
                decoder_control[dec_name].append({
                    "label": label,
                    "out_emb_rms": round(out_rms, 8),
                    "out_rand_rms": round(rand_rms, 8),
                    "emb_over_rand": round(out_rms / max(rand_rms, 1e-30), 8),
                })

        print(f"    [msg] {label:14s} {message}  {time.time() - t0:.1f}s", flush=True)

    summary = {}
    for source in matrix:
        summary[source] = {}
        for det_name in ("base_det", "adapted_det"):
            s = summarize_scores(matrix[source][det_name], det_name)
            s.update(pair_summary(residuals[source]))
            summary[source][det_name] = s

    composer_summary = {}
    for name in composers:
        composer_summary[name] = {}
        for det_name in ("base_det", "adapted_det"):
            composer_summary[name][det_name] = summarize_scores(
                composer_rows[name][det_name], det_name)
        sens = composer_sensitivity[name]
        composer_summary[name]["message_sensitivity"] = {
            "mean_gain": round(float(np.mean([r["gain"] for r in sens])), 8),
            "min_gain": round(float(np.min([r["gain"] for r in sens])), 8),
            "max_gain": round(float(np.max([r["gain"] for r in sens])), 8),
            "mean_emb_delta_rms": round(float(np.mean([r["emb_delta_rms"] for r in sens])), 8),
            "mean_out_delta_rms": round(float(np.mean([r["out_delta_rms"] for r in sens])), 8),
        }

    return {
        "sample": sample,
        "n_samples": int(n),
        "duration_sec": round(n / C.SR, 4),
        "matrix": matrix,
        "composer_rows": composer_rows,
        "summary": summary,
        "composer_summary": composer_summary,
        "embedding_sensitivity": {
            name: {
                "mean_delta_rms": round(float(np.mean([r["emb_delta_rms"] for r in rows])), 8),
                "min_delta_rms": round(float(np.min([r["emb_delta_rms"] for r in rows])), 8),
                "max_delta_rms": round(float(np.max([r["emb_delta_rms"] for r in rows])), 8),
            }
            for name, rows in embedding_sensitivity.items()
        },
        "decoder_control": {
            name: {
                "mean_out_emb_rms": round(float(np.mean([r["out_emb_rms"] for r in rows])), 8),
                "mean_out_rand_rms": round(float(np.mean([r["out_rand_rms"] for r in rows])), 8),
                "mean_emb_over_rand": round(float(np.mean([r["emb_over_rand"] for r in rows])), 8),
                "min_emb_over_rand": round(float(np.min([r["emb_over_rand"] for r in rows])), 8),
                "max_emb_over_rand": round(float(np.max([r["emb_over_rand"] for r in rows])), 8),
            }
            for name, rows in decoder_control.items()
        },
        "composer_delta_note": (
            "Per-message output deltas are recorded in composer_sensitivity; "
            "raw waveforms are intentionally not retained."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ids", nargs="+", default=DEFAULT_IDS)
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    manifest = json.loads((REPO / "data/bench/manifest.json").read_text())
    rows = {row["id"]: row for row in manifest["samples"]["test"]}
    samples = [rows[i] for i in args.ids]

    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    print(f"[load] models on {len(samples)} clips", flush=True)
    models = C.load_models(load_mask=False, threads=args.threads)
    print(f"[load] {models.load_seconds}s", flush=True)

    doc = {
        "schema": "a045.at_payload_diagnosis.v1",
        "generated_at": utc_now(),
        "identity": (
            "Read-only diagnostic. A_T is the released step-600 adapted "
            "AudioSeal; base is the official AudioSeal. No threshold, no "
            "training, no weight modification."
        ),
        "messages": MESSAGES,
        "environment": run_smoke.environment(),
        "model_load_seconds": models.load_seconds,
        "weight_diffs": {
            "encoder": module_diff(models.base_gen.encoder, models.adapted_gen.encoder),
            "msg_processor": module_diff(
                models.base_gen.msg_processor, models.adapted_gen.msg_processor),
            "decoder": module_diff(models.base_gen.decoder, models.adapted_gen.decoder),
        },
        "clips": [],
    }

    for index, sample in enumerate(samples):
        print(f"[clip {index + 1}/{len(samples)}] {sample['id']}", flush=True)
        try:
            doc["clips"].append(run_clip(models, sample, args.threads))
        except Exception as exc:
            import traceback
            doc.setdefault("failures", []).append({
                "sample_id": sample["id"],
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            })
            print(f"[fail] {sample['id']}: {exc}", flush=True)
        doc["elapsed_seconds"] = round(time.time() - started, 4)
        out.write_text(json.dumps(doc, ensure_ascii=False, indent=2))
        print(f"[checkpoint] {out}", flush=True)

    doc["generated_at_end"] = utc_now()
    doc["elapsed_seconds"] = round(time.time() - started, 4)
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=2))

    # Human-readable compact table.
    lines = ["# A_T payload diagnosis summary", "",
             f"generated_at: {doc['generated_at_end']}", ""]
    for clip in doc["clips"]:
        lines.append(f"## {clip['sample']['id']} ({clip['duration_sec']}s)")
        lines.append("")
        lines.append("| source | detector | unique bits | exact match | mean bit acc | presence min..max | varying bit positions |")
        lines.append("|---|---|---:|---:|---:|---|---|")
        for source, dets in clip["summary"].items():
            for det_name, s in dets.items():
                lines.append(
                    f"| {source} | {det_name} | {s['unique_patterns']} | "
                    f"{s['exact_match_count']}/8 | {s['mean_bit_acc']:.3f} | "
                    f"{s['presence_min']:.3f}..{s['presence_max']:.3f} | "
                    f"{s['varying_bit_positions']} |")
        lines.append("")
        lines.append("| composer | detector | unique bits | exact match | mean bit acc | mean gain |")
        lines.append("|---|---|---:|---:|---:|---:|")
        for name, s in clip["composer_summary"].items():
            sens = s["message_sensitivity"]
            for det_name in ("base_det", "adapted_det"):
                d = s[det_name]
                lines.append(
                    f"| {name} | {det_name} | {d['unique_patterns']} | "
                    f"{d['exact_match_count']}/8 | {d['mean_bit_acc']:.3f} | "
                    f"{sens['mean_gain']:.6g} |")
        lines.append("")
    summary_path = out.with_suffix(".md")
    summary_path.write_text("\n".join(lines) + "\n")
    print(f"[out] {out}", flush=True)
    print(f"[out] {summary_path}", flush=True)
    print(f"[time] {time.time() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()