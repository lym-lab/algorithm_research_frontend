"""Train the learned decision layer on Huawei Cloud (GPU).

The paper's extraction rule is a fixed threshold on the SSVR of every frame
(Eq. (20))::

    w'(i) = 1  iff  SSVR'(i) > 1

Our extension replaces that threshold by a small MLP that uses the *sequence*
context of the SSVR.  To make the comparison fair and honest the script

1. embeds random watermarks into real speech (THCHS-30 subset),
2. applies content-preserving and de-synchronisation attacks,
3. **holds out a set of attack types completely** (``--unseen``), so the
   improvement is measured on attacks the network has never seen,
4. **holds out whole utterances** (``--test-utts``) so the evaluation is on
   unseen speech as well,
5. trains the MLP of :mod:`wm.detector` to recover the payload bits,
6. compares the learned detector against the paper's fixed-threshold rule.

Only attacks that preserve the bit alignment (the common CPOs) are used for
training: a de-synchronisation attack shifts the frames, so *no* detector --
learned or not -- can recover those bits.  The de-synchronisation attacks are
therefore reported separately as the hard limit of the method.

Usage (on a Huawei Cloud GPU instance / ModelArts notebook)::

    python scripts/train_detector.py --manifest data/thchs30/manifest.txt \
        --num-utts 40 --epochs 40 --out models/detector.pt
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wm.attacks import COMMON_ATTACKS, DESYNC_ATTACKS, apply_attack  # noqa: E402
from wm.detector import extract_features  # noqa: E402

try:
    # 这几个名字只在 wm.detector 的 torch 分支里定义
    from wm.detector import (  # noqa: E402
        load_decision_layer,
        predict_decision_layer,
        save_decision_layer,
        train_decision_layer,
    )
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "[!] 训练判决层需要 PyTorch。\n"
        "    pip install -r requirements-train.txt\n"
        "    华为云 T4（Tesla 驱动 470.223.02 / CUDA 11.4）请用匹配版本：\n"
        "    pip install torch==2.0.1 --index-url https://download.pytorch.org/whl/cu117"
    ) from exc
from wm.dtcwt import DTCWT  # noqa: E402
from wm.features import WatermarkConfig, compute_energy, frame_signal  # noqa: E402
from wm.metrics import ber  # noqa: E402
from wm.paths import resolve_audio_path  # noqa: E402
from wm.watermark import embed_watermark, extract_watermark  # noqa: E402


ALIGNED = list(COMMON_ATTACKS) + ["NONE"]
DESYNC = list(DESYNC_ATTACKS)


def load_utterances(manifest: Path, num: int):
    import soundfile as sf

    out = []
    for line in manifest.read_text(encoding="utf-8").split():
        if len(out) >= num:
            break
        try:
            x, sr = sf.read(str(resolve_audio_path(line)), dtype="float32", always_2d=False)
        except Exception:
            continue
        if x.ndim > 1:
            x = x.mean(axis=1)
        out.append(np.asarray(x, dtype=float))
    return out


def build_dataset(utts, j: int, d: float, seed: int = 0, attacks_per_utt: int = 3):
    """Return ``(X, y, meta)`` with one feature row per frame of one attack."""
    rng = np.random.default_rng(seed)
    dt = DTCWT(3)
    cfg = WatermarkConfig(n_bits=500, frame_len=320, sampling_interval=j, embed_depth=d)

    feats, labels, meta = [], [], []
    for k, x in enumerate(utts):
        res = embed_watermark(x, cfg, dtcwt=dt)
        if attacks_per_utt and attacks_per_utt < len(ALIGNED):
            picks = rng.choice(len(ALIGNED), size=attacks_per_utt, replace=False)
        else:
            picks = np.arange(len(ALIGNED))
        for pi in picks:
            atk = ALIGNED[pi]
            y = res.signal if atk == "NONE" else apply_attack(
                atk, res.signal, cfg.fs, seed=int(rng.integers(1 << 30))
            )
            det = extract_watermark(y, cfg, dtcwt=dt)
            n = min(len(det["ssvr"]), len(res.bits))
            energy = compute_energy(frame_signal(y, 320))[:n]
            feats.append(extract_features(det["ssvr"][:n], energy))
            labels.append(res.bits[:n])
            meta.append({"attack": atk, "utt": k, "n": n})
        print(f"[data] utterance {k + 1}/{len(utts)} done", flush=True)
    return np.concatenate(feats), np.concatenate(labels), meta


def _slice(meta, X, y, utt_lo, utt_hi, attacks):
    """Row mask of the frames belonging to the given utterances/attacks."""
    rows = []
    off = 0
    for m in meta:
        lo = off
        off += m["n"]
        if m["utt"] < utt_lo or m["utt"] >= utt_hi:
            continue
        if attacks is not None and m["attack"] not in attacks:
            continue
        rows.append(np.arange(lo, off))
    if not rows:
        return np.zeros(0, dtype=int)
    return np.concatenate(rows)


def build_desync_eval(utts, j: int, d: float, utt_lo: int, utt_hi: int):
    """Feature/labelled rows for the de-synchronisation attacks.

    These attacks shift or crop the signal, therefore the frame ``i`` of the
    received audio does **not** carry bit ``i`` any more.  They are reported
    separately because no bit-synchronous detector can recover them -- they
    mark the hard limit of the method, not a failure of the learned layer.
    """
    dt = DTCWT(3)
    cfg = WatermarkConfig(n_bits=500, frame_len=320, sampling_interval=j, embed_depth=d)
    feats, labels, meta = [], [], []
    for k in range(utt_lo, min(utt_hi, len(utts))):
        x = utts[k]
        res = embed_watermark(x, cfg, dtcwt=dt)
        for atk in DESYNC:
            y = apply_attack(atk, res.signal, cfg.fs, seed=k)
            det = extract_watermark(y, cfg, dtcwt=dt)
            n = min(len(det["ssvr"]), len(res.bits))
            energy = compute_energy(frame_signal(y, 320))[:n]
            feats.append(extract_features(det["ssvr"][:n], energy))
            labels.append(res.bits[:n])
            meta.append({"attack": atk, "utt": k, "n": n})
    if not feats:
        return np.zeros((0, 8), dtype=np.float32), np.zeros(0, dtype=np.int8), []
    return np.concatenate(feats), np.concatenate(labels), meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/thchs30/manifest.txt")
    ap.add_argument("--num-utts", type=int, default=40)
    ap.add_argument("--j", type=int, default=8)
    ap.add_argument("--d", type=float, default=0.3)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--attacks-per-utt", type=int, default=0, help="0 = use every aligned attack for every utterance")
    ap.add_argument(
        "--unseen",
        nargs="*",
        default=["LF4", "LF6", "MP3128", "MP364"],
        help="attack types removed from the training set and used only for "
             "testing the generalisation of the learned layer",
    )
    ap.add_argument("--test-utts", type=int, default=8, help="held-out utterances at the end")
    ap.add_argument("--out", default="models/detector.pt")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    try:
        import torch

        device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[train] device = {device}")
        if device == "cuda":
            print(f"[train] GPU: {torch.cuda.get_device_name(0)}")
    except Exception as exc:
        print(f"[train] torch unavailable ({exc}); falling back to classical detector")
        return

    utts = load_utterances(Path(args.manifest), args.num_utts)
    if not utts:
        raise SystemExit("no utterances found")
    n_test = min(args.test_utts, max(1, len(utts) // 5))
    n_train_utts = len(utts) - n_test
    unseen = [a for a in args.unseen if a in ALIGNED]
    seen = [a for a in ALIGNED if a not in unseen]
    print(f"[train] {len(utts)} utterances ({n_train_utts} train / {n_test} test), "
          f"j={args.j}, d={args.d}")
    print(f"[train] unseen attack types (test only): {unseen}")
    print(f"[train] seen attack types (training):   {seen}")

    t0 = time.time()
    X, y, meta = build_dataset(utts, args.j, args.d, attacks_per_utt=args.attacks_per_utt)
    print(f"[train] dataset: {X.shape[0]} frames, {X.shape[1]} features, "
          f"{time.time() - t0:.1f}s")

    tr_rows = _slice(meta, X, y, 0, n_train_utts, seen)
    te_rows = _slice(meta, X, y, n_train_utts, len(utts), seen)
    un_rows = _slice(meta, X, y, n_train_utts, len(utts), unseen)
    print(f"[train] train frames={len(tr_rows)}  test-seen={len(te_rows)}  "
          f"test-unseen={len(un_rows)}")

    model, hist = train_decision_layer(X[tr_rows], y[tr_rows], epochs=args.epochs,
                                       device=device)

    # ------------------------------------------------------------------
    # evaluation
    # ------------------------------------------------------------------
    thr = (X[:, 0] > 1.0).astype(np.int8)
    mlp = predict_decision_layer(model, X, device=device)

    def _ber(rows):
        if len(rows) == 0:
            return float("nan")
        return round(float(ber(y[rows], thr[rows])), 4)

    def _ber_mlp(rows):
        if len(rows) == 0:
            return float("nan")
        return round(float(ber(y[rows], mlp[rows])), 4)

    summary = {
        "seen_attacks": {
            "threshold_ber_percent": _ber(te_rows),
            "learned_ber_percent": _ber_mlp(te_rows),
        },
        "unseen_attacks": {
            "attack_types": unseen,
            "threshold_ber_percent": _ber(un_rows),
            "learned_ber_percent": _ber_mlp(un_rows),
        },
    }

    # per-attack table on the held-out utterances
    rows_out = []
    for atk in ALIGNED:
        group = "unseen" if atk in unseen else "seen"
        r = _slice(meta, X, y, n_train_utts, len(utts), [atk])
        rows_out.append(
            {
                "attack": atk, "group": group,
                "threshold_ber_percent": _ber(r),
                "learned_ber_percent": _ber_mlp(r),
                "n_frames": int(len(r)),
            }
        )

    # de-synchronisation attacks: evaluated on the held-out utterances
    dx, dy, dmeta = build_desync_eval(utts, args.j, args.d, n_train_utts, len(utts))
    dthr = (dx[:, 0] > 1.0).astype(np.int8) if len(dx) else np.zeros(0, dtype=np.int8)
    dmlp = predict_decision_layer(model, dx, device=device) if len(dx) else np.zeros(0, dtype=np.int8)
    for atk in DESYNC:
        r = _slice(dmeta, dx, dy, 0, len(utts), [atk])
        if len(r) == 0:
            continue
        rows_out.append(
            {
                "attack": atk, "group": "desync",
                "threshold_ber_percent": round(float(ber(dy[r], dthr[r])), 4),
                "learned_ber_percent": round(float(ber(dy[r], dmlp[r])), 4),
                "n_frames": int(len(r)),
            }
        )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_decision_layer(model, str(out))
    print(f"[train] saved -> {out}")

    csv_path = out.parent.parent / "results" / "detector_per_attack.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        w.writeheader()
        w.writerows(rows_out)
    print(f"[train] per-attack table -> {csv_path}")

    desync_rows = [r for r in rows_out if r["group"] == "desync"]
    if desync_rows:
        n_d = sum(r["n_frames"] for r in desync_rows)
        t_d = sum(r["threshold_ber_percent"] * r["n_frames"] for r in desync_rows) / n_d
        l_d = sum(r["learned_ber_percent"] * r["n_frames"] for r in desync_rows) / n_d
        summary["desync_attacks"] = {
            "threshold_ber_percent": round(t_d, 4),
            "learned_ber_percent": round(l_d, 4),
        }

    report = {
        "device": device,
        "n_frames": int(X.shape[0]),
        "n_train_frames": int(len(tr_rows)),
        "j": args.j,
        "d": args.d,
        "epochs": args.epochs,
        "train_utterances": n_train_utts,
        "test_utterances": n_test,
        "seen_attacks": seen,
        "unseen_attacks": unseen,
        "ber_threshold_percent_seen": summary["seen_attacks"]["threshold_ber_percent"],
        "ber_learned_percent_seen": summary["seen_attacks"]["learned_ber_percent"],
        "ber_threshold_percent_unseen": summary["unseen_attacks"]["threshold_ber_percent"],
        "ber_learned_percent_unseen": summary["unseen_attacks"]["learned_ber_percent"],
        "ber_threshold_percent_desync": summary.get("desync_attacks", {}).get(
            "threshold_ber_percent"),
        "ber_learned_percent_desync": summary.get("desync_attacks", {}).get(
            "learned_ber_percent"),
        "final_train_acc": round(float(hist["acc"][-1]), 4),
        "final_val_acc": round(float(hist["val_acc"][-1]), 4),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out.parent / "detector_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))

    for row in rows_out:
        print(f"[eval] {row['attack']:10s} ({row['group']:6s}) "
              f"threshold={row['threshold_ber_percent']:6.2f}%  "
              f"learned={row['learned_ber_percent']:6.2f}%")


if __name__ == "__main__":
    main()
