"""将开源中英混说语料 BAAI/CS-Dialogue（NeurIPS 2026，CC-BY-NC-SA-4.0）组织为 a090 Table 3 的 Kaldi 目录。

定位：作为付费 LDC 语料 SEAME（LDC2015S04）的开源替代，与上游 `prepare_seame.py` 保持完全一致的
Kaldi 目录结构与评测口径：
  - 按官方人工标注 TAG 分为三类子集：`<EN>` -> `en`、`<CN>` -> `zh`、`<MIX>` -> `cs`
  - 按官方 `dev`（18F+12M=30 说话人）/ `test`（16F+14M=30 说话人）严格说话人互斥划分
  - 输出目录（可直接喂给 `tools/a090_b2_baseline.py`、`tools/run_a090_anon.py`、`tools/run_a090_eval.py`）：
      csdialogue-{en,zh,cs}_{dev,test}_{enrolls,trials_f,trials_m}

用法：
  # 全量 dev/test Kaldi 目录
  /opt/e2e-a090-venv/bin/python tools/build_a090_csdialogue_kaldi.py \\
      --raw-dir /opt/e2e/third_party/data/cs_dialogue_raw \\
      --out /opt/e2e/third_party/data/csdialogue/kaldi --full

  # CPU 快速子集（每性别 5 人，每说话人 5 enroll + 最多 10 trial）
  /opt/e2e-a090-venv/bin/python tools/build_a090_csdialogue_kaldi.py \\
      --raw-dir /opt/e2e/third_party/data/cs_dialogue_raw \\
      --out /opt/e2e/third_party/data/csdialogue_fast/kaldi \\
      --spks-per-gender 5 --enroll-utts 5 --max-trials 10

  # 仅校验已有 Kaldi 目录
  /opt/e2e-a090-venv/bin/python tools/build_a090_csdialogue_kaldi.py \\
      --validate /opt/e2e/third_party/data/csdialogue/kaldi
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import soundfile as sf

TAG_TO_LANG = {
    "<EN>": "en",
    "<CN>": "zh",
    "<MIX>": "cs",
}

_INLINE_TAG_RE = re.compile(r"<[^>]+>")
_MULTI_SPACE_RE = re.compile(r"\s+")


@dataclass
class Utt:
    utt_id: str
    spk: str
    gender: str  # 'f' or 'm'
    lang: str    # 'en' | 'zh' | 'cs'
    path: Path
    text: str
    dur: float


def clean_csdialogue_text(text: str) -> str:
    """清除 <SPK/>、<FIL/>、<NON/> 等标注标签并规整空白，保留中英文自然文本。"""
    s = _INLINE_TAG_RE.sub(" ", text or "")
    s = _MULTI_SPACE_RE.sub(" ", s).strip()
    return s


def load_information_index(meta_path: Path) -> dict[str, tuple[str, str, str, str]]:
    """解析 Information_Index.txt -> {utt_id: (spk_id, gender_fm, lang, clean_text)}。"""
    meta: dict[str, tuple[str, str, str, str]] = {}
    with meta_path.open("r", encoding="utf-8", errors="ignore") as f:
        header = f.readline()
        if not header:
            return meta
        for line in f:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 9:
                continue
            spk_raw, gender_raw, _age, _reg, _dev, _topic, wav_id, tag, script = parts[:9]
            lang = TAG_TO_LANG.get(tag.strip())
            gender = gender_raw.strip().lower()
            if lang is None or gender not in ("f", "m"):
                continue
            utt_id = wav_id[:-4] if wav_id.lower().endswith(".wav") else wav_id
            spk_id = f"csd_{spk_raw.strip()}"
            meta[utt_id] = (spk_id, gender, lang, clean_csdialogue_text(script))
    return meta


def resolve_wav_path(extracted_root: Path, rel_path: str) -> Path | None:
    """兼容不同解压前缀，定位真实 wav 文件。"""
    cands = [
        extracted_root / rel_path,
        extracted_root / "data" / rel_path,
    ]
    # 兼容去掉顶层 short_wav/ 前缀的情况
    if rel_path.startswith("short_wav/"):
        cands.append(extracted_root / rel_path[len("short_wav/"):])
    for p in cands:
        if p.is_file():
            return p.resolve()
    return None


def _write_kaldi_dir(
    out_dir: Path,
    utts: list[Utt],
    *,
    is_enroll: bool,
    enroll_spks_by_gender: dict[str, list[str]] | None = None,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    utts = sorted(utts, key=lambda u: u.utt_id)

    spk2utts: dict[str, list[str]] = defaultdict(list)
    spk2gender: dict[str, str] = {}
    wav_lines, u2s_lines, txt_lines, dur_lines = [], [], [], []
    for u in utts:
        wav_lines.append(f"{u.utt_id} {u.path}\n")
        u2s_lines.append(f"{u.utt_id} {u.spk}\n")
        txt_lines.append(f"{u.utt_id} {u.text}\n")
        dur_lines.append(f"{u.utt_id} {u.dur:.3f}\n")
        spk2utts[u.spk].append(u.utt_id)
        spk2gender[u.spk] = u.gender

    (out_dir / "wav.scp").write_text("".join(wav_lines), encoding="utf-8")
    (out_dir / "utt2spk").write_text("".join(u2s_lines), encoding="utf-8")
    (out_dir / "spk2utt").write_text(
        "".join(f"{s} {' '.join(us)}\n" for s, us in sorted(spk2utts.items())),
        encoding="utf-8",
    )
    (out_dir / "spk2gender").write_text(
        "".join(f"{s} {g}\n" for s, g in sorted(spk2gender.items())),
        encoding="utf-8",
    )
    (out_dir / "text").write_text("".join(txt_lines), encoding="utf-8")
    (out_dir / "utt2dur").write_text("".join(dur_lines), encoding="utf-8")

    stats = {"utts": len(utts), "spks": len(spk2utts)}
    if is_enroll:
        (out_dir / "enrolls").write_text(
            "".join(f"{u.utt_id}\n" for u in utts), encoding="utf-8"
        )
    else:
        assert enroll_spks_by_gender is not None
        trial_lines = []
        n_tgt = 0
        n_non = 0
        for u in utts:
            for es in enroll_spks_by_gender.get(u.gender, []):
                is_t = (es == u.spk)
                lbl = "target" if is_t else "nontarget"
                trial_lines.append(f"{es} {u.utt_id} {lbl}\n")
                if is_t:
                    n_tgt += 1
                else:
                    n_non += 1
        (out_dir / "trials").write_text("".join(trial_lines), encoding="utf-8")
        stats["trials_target"] = n_tgt
        stats["trials_nontarget"] = n_non
    return stats


def validate_kaldi_root(kaldi_root: Path) -> list[str]:
    """校验生成的 CS-Dialogue Kaldi 目录是否满足上游 run_evaluation.py 全部不变量。"""
    errs: list[str] = []
    subdirs = sorted(d for d in kaldi_root.iterdir() if d.is_dir() and (d / "wav.scp").is_file())
    if not subdirs:
        return [f"未发现任何含 wav.scp 的子目录: {kaldi_root}"]

    for d in subdirs:
        req = ["wav.scp", "utt2spk", "spk2utt", "spk2gender", "text", "utt2dur"]
        for fn in req:
            if not (d / fn).is_file():
                errs.append(f"{d.name}: 缺少 {fn}")
        wavs = {}
        for line in (d / "wav.scp").read_text(encoding="utf-8").splitlines():
            p = line.strip().split(" ", 1)
            if len(p) == 2:
                wavs[p[0]] = p[1]
        if not wavs:
            errs.append(f"{d.name}: wav.scp 为空")
            continue
        # 抽检前 3 条音频确实存在
        for uid, wp in list(wavs.items())[:3]:
            if not Path(wp).is_file():
                errs.append(f"{d.name}: 音频不存在 {uid} -> {wp}")

        if d.name.endswith("_enrolls"):
            ef = d / "enrolls"
            if not ef.is_file() or not ef.read_text(encoding="utf-8").strip():
                errs.append(f"{d.name}: 缺少或空的 enrolls 文件")
        elif "_trials_" in d.name:
            tf = d / "trials"
            if not tf.is_file():
                errs.append(f"{d.name}: 缺少 trials 文件")
                continue
            n_t = n_n = 0
            for line in tf.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) != 3 or parts[2] not in ("target", "nontarget"):
                    errs.append(f"{d.name}: 非法 trials 行: {line}")
                    break
                if parts[2] == "target":
                    n_t += 1
                else:
                    n_n += 1
            if n_t == 0 or n_n == 0:
                errs.append(f"{d.name}: trials 缺正/负样本 (target={n_t}, nontarget={n_n})")
    return errs


def build(
    raw_dir: Path,
    out_kaldi: Path,
    *,
    splits: tuple[str, ...] = ("dev", "test"),
    langs: tuple[str, ...] = ("en", "zh", "cs"),
    min_dur: float = 1.5,
    spks_per_gender: int | None = None,
    enroll_utts: int = 10,
    max_trials: int | None = None,
    seed: int = 20251214,
) -> dict:
    meta_path = raw_dir / "index" / "meta" / "Information_Index.txt"
    if not meta_path.is_file():
        raise FileNotFoundError(f"缺少元数据文件: {meta_path}")
    meta = load_information_index(meta_path)
    extracted_root = raw_dir / "extracted"

    rng = random.Random(seed)
    summary: dict[str, dict] = {}
    missing_wavs = 0

    for split in splits:
        scp_path = raw_dir / "index" / split / "wav.scp"
        txt_path = raw_dir / "index" / split / "text"
        if not scp_path.is_file():
            raise FileNotFoundError(f"缺少 {scp_path}")
        txt_map: dict[str, str] = {}
        if txt_path.is_file():
            for line in txt_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                p = line.strip().split(None, 1)
                if len(p) == 2:
                    txt_map[p[0]] = clean_csdialogue_text(p[1])

        # 按 lang -> gender -> spk 收集满足 min_dur 的句子
        bucket: dict[str, dict[str, dict[str, list[Utt]]]] = {
            lg: {"f": defaultdict(list), "m": defaultdict(list)} for lg in langs
        }
        for line in scp_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            p = line.strip().split(None, 1)
            if len(p) != 2:
                continue
            uid, rel = p
            info = meta.get(uid)
            if info is None:
                continue
            spk, gender, lg, meta_txt = info
            if lg not in bucket:
                continue
            wp = resolve_wav_path(extracted_root, rel)
            if wp is None:
                missing_wavs += 1
                continue
            dur = float(sf.info(str(wp)).duration)
            if dur < min_dur:
                continue
            text = txt_map.get(uid) or meta_txt
            if not text:
                continue
            bucket[lg][gender][spk].append(Utt(uid, spk, gender, lg, wp, text, dur))

        for lg in langs:
            enroll_all: list[Utt] = []
            trials_f: list[Utt] = []
            trials_m: list[Utt] = []
            enroll_spks_by_gender: dict[str, list[str]] = {"f": [], "m": []}

            for g in ("f", "m"):
                # 仅保留至少有 2 条有效句的说话人（确保 enroll 与 trial 非空且互斥）
                cand_spks = sorted(s for s, us in bucket[lg][g].items() if len(us) >= 2)
                if spks_per_gender is not None:
                    cand_spks = cand_spks[:spks_per_gender]
                for spk in cand_spks:
                    us = list(bucket[lg][g][spk])
                    # 按 utt_id 排序后再确定性打乱，保证跨机器完全可复现
                    us.sort(key=lambda x: x.utt_id)
                    rng.shuffle(us)
                    n_enr = min(enroll_utts, max(1, len(us) // 2))
                    enr = us[:n_enr]
                    tri = us[n_enr:]
                    if max_trials is not None:
                        tri = tri[:max_trials]
                    if not enr or not tri:
                        continue
                    enroll_spks_by_gender[g].append(spk)
                    enroll_all.extend(enr)
                    if g == "f":
                        trials_f.extend(tri)
                    else:
                        trials_m.extend(tri)

            prefix = f"csdialogue-{lg}_{split}"
            summary[f"{prefix}_enrolls"] = _write_kaldi_dir(
                out_kaldi / f"{prefix}_enrolls", enroll_all, is_enroll=True
            )
            summary[f"{prefix}_trials_f"] = _write_kaldi_dir(
                out_kaldi / f"{prefix}_trials_f",
                trials_f,
                is_enroll=False,
                enroll_spks_by_gender=enroll_spks_by_gender,
            )
            summary[f"{prefix}_trials_m"] = _write_kaldi_dir(
                out_kaldi / f"{prefix}_trials_m",
                trials_m,
                is_enroll=False,
                enroll_spks_by_gender=enroll_spks_by_gender,
            )

    manifest = {
        "source": "BAAI/CS-Dialogue (CC-BY-NC-SA-4.0)",
        "min_dur": min_dur,
        "spks_per_gender": spks_per_gender,
        "enroll_utts": enroll_utts,
        "max_trials": max_trials,
        "seed": seed,
        "missing_wavs": missing_wavs,
        "subsets": summary,
    }
    out_kaldi.mkdir(parents=True, exist_ok=True)
    (out_kaldi / "csdialogue_build_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="/opt/e2e/third_party/data/cs_dialogue_raw")
    ap.add_argument("--out", default="/opt/e2e/third_party/data/csdialogue/kaldi")
    ap.add_argument("--full", action="store_true", help="使用全部 dev/test 说话人与全部有效句子")
    ap.add_argument("--spks-per-gender", type=int, default=5, help="非 --full 时每性别说话人数")
    ap.add_argument("--enroll-utts", type=int, default=10, help="每说话人 enroll 句数上限")
    ap.add_argument("--max-trials", type=int, default=10, help="非 --full 时每说话人 trial 句数上限")
    ap.add_argument("--min-dur", type=float, default=1.5, help="过滤超短应答句的最小时长（秒）")
    ap.add_argument("--seed", type=int, default=20251214)
    ap.add_argument("--validate", default="", help="仅校验指定 Kaldi 根目录")
    args = ap.parse_args()

    if args.validate:
        errs = validate_kaldi_root(Path(args.validate))
        if errs:
            print("VALIDATION FAILED:", file=sys.stderr)
            for e in errs:
                print(" -", e, file=sys.stderr)
            return 1
        print(f"ALL VALIDATED: {args.validate}")
        return 0

    manifest = build(
        Path(args.raw_dir),
        Path(args.out),
        min_dur=args.min_dur,
        spks_per_gender=None if args.full else args.spks_per_gender,
        enroll_utts=args.enroll_utts,
        max_trials=None if args.full else args.max_trials,
        seed=args.seed,
    )
    for k, v in manifest["subsets"].items():
        print(f"[csdialogue] {k:32s} {v}")
    errs = validate_kaldi_root(Path(args.out))
    if errs:
        print("VALIDATION FAILED:", file=sys.stderr)
        for e in errs:
            print(" -", e, file=sys.stderr)
        return 1
    print(f"ALL VALIDATED: {args.out} (missing_wavs={manifest['missing_wavs']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
