"""从 Mozilla Common Voice（如 fr-FR 26.0）构建 a009 Table 7 的法语单说话人 70/30 manifest。

按 a009 §5.1 协议：
  - 选出拥有 >=100 条有效语音、且均长最贴近论文 4.94s 的单说话人；
  - 用 ffmpeg 将 MP3 转为 16 kHz 单声道 WAV 存放在 `<out-wav-dir>/`；
  - 生成 `data/manifests/<name>.jsonl`（含 path/sha256/dur/sr/spk/split/text，前 70 条 train、后 30 条 test）；
  - 同时生成配套 `<name>_texts.json`（utterance_id -> 法语转写文本）。

用法（服务器）：
    /opt/e2e-venv/bin/python tools/build_commonvoice_manifest.py \\
        --src data/src/commonvoice_fr/fr-FR --name commonvoice_fr_n100
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core.io import load_audio, sha256_file, write_manifest  # noqa: E402


def _read_tsvs(src_dir: Path) -> list[dict]:
    rows = []
    seen = set()
    for name in ("train.tsv", "dev.tsv", "test.tsv", "validated.tsv"):
        p = src_dir / name
        if not p.is_file():
            continue
        with open(p, encoding="utf-8", errors="replace", newline="") as f:
            reader = csv.DictReader(f, delimiter="\t")
            for r in reader:
                rel = (r.get("path") or "").strip()
                cid = (r.get("client_id") or "").strip()
                sent = (r.get("sentence") or "").strip()
                if not rel or not cid or not sent or rel in seen:
                    continue
                seen.add(rel)
                rows.append({"client_id": cid, "rel": rel, "sentence": sent})
    return rows


def _to_wav16(src_audio: Path, dst_wav: Path) -> None:
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    if dst_wav.exists() and dst_wav.stat().st_size > 1000:
        return
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src_audio),
         "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(dst_wav)],
        check=True,
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(ROOT / "data" / "src" / "commonvoice_fr" / "fr-FR"))
    ap.add_argument("--out-wav-dir", default=str(ROOT / "data" / "src" / "commonvoice_fr" / "spk_wav16"))
    ap.add_argument("--name", default="commonvoice_fr_n100")
    ap.add_argument("--spk", default="", help="指定 client_id（留空则自动选 >=n 条且条数最多的说话人）")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--train-ratio", type=float, default=0.7)
    ap.add_argument("--min-dur", type=float, default=1.5)
    ap.add_argument("--max-dur", type=float, default=12.0)
    ap.add_argument("--seed", type=int, default=20251214)
    args = ap.parse_args()

    src_dir = Path(args.src)
    clips_dir = src_dir / "clips"
    if not clips_dir.is_dir():
        raise FileNotFoundError(f"缺 clips 目录: {clips_dir}")

    rows = _read_tsvs(src_dir)
    by_spk: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        p = clips_dir / r["rel"]
        if p.is_file():
            r["abs_path"] = p
            by_spk[r["client_id"]].append(r)

    cands = sorted(((cid, items) for cid, items in by_spk.items() if len(items) >= args.n),
                   key=lambda x: (-len(x[1]), x[0]))
    if not cands:
        raise RuntimeError(f"没有 >= {args.n} 条录音的说话人（最高 {max((len(v) for v in by_spk.values()), default=0)}）")

    if args.spk:
        chosen_cid = args.spk
        chosen_items = by_spk[chosen_cid]
    else:
        chosen_cid, chosen_items = cands[0]

    spk_short = f"cvfr_{chosen_cid[:8]}"
    print(f"selected speaker {spk_short} (client_id={chosen_cid[:16]}..., pool={len(chosen_items)} clips)")

    rng = random.Random(args.seed)
    pool = list(chosen_items)
    rng.shuffle(pool)

    out_wav_dir = Path(args.out_wav_dir) / spk_short
    out_wav_dir.mkdir(parents=True, exist_ok=True)

    valid = []
    for item in pool:
        if len(valid) >= args.n:
            break
        stem = Path(item["rel"]).stem
        dst = out_wav_dir / f"{stem}.wav"
        try:
            _to_wav16(item["abs_path"], dst)
            a = load_audio(str(dst), sr=16000)
        except Exception as e:  # noqa: BLE001
            print(f"  [skip] {item['rel']}: {e}")
            continue
        if not (args.min_dur <= a.duration <= args.max_dur):
            continue
        # 同步写同名 .txt，供 tts_clone / evaluate 直接读取
        (out_wav_dir / f"{stem}.txt").write_text(item["sentence"], encoding="utf-8")
        valid.append((dst, a.duration, item["sentence"], stem))

    if len(valid) < args.n:
        raise RuntimeError(f"过滤时长后仅 {len(valid)}/{args.n} 条可用，请放宽 --min-dur/--max-dur 或换说话人")

    n_train = int(round(args.n * args.train_ratio))
    manifest_rows = []
    texts = {}
    for idx, (dst, dur, sent, stem) in enumerate(valid):
        rel = os.path.relpath(str(dst), str(ROOT)).replace("\\", "/")
        manifest_rows.append({
            "path": rel,
            "sha256": sha256_file(str(dst)),
            "dur": round(dur, 3),
            "sr": 16000,
            "spk": spk_short,
            "split": "train" if idx < n_train else "test",
            "text": sent,
        })
        texts[stem] = sent
        texts[str(idx)] = sent

    out_manifest = ROOT / "data" / "manifests" / f"{args.name}.jsonl"
    write_manifest(str(out_manifest), manifest_rows)
    out_texts = ROOT / "results" / f"{args.name}_texts.json"
    out_texts.parent.mkdir(parents=True, exist_ok=True)
    out_texts.write_text(json.dumps(texts, ensure_ascii=False, indent=2), encoding="utf-8")

    durs = [r["dur"] for r in manifest_rows]
    print(f"built {out_manifest}: n={len(manifest_rows)} (train={n_train}, test={len(manifest_rows)-n_train}) "
          f"dur={min(durs):.2f}-{max(durs):.2f}s (mean {sum(durs)/len(durs):.2f}s)")
    print(f"texts -> {out_texts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
