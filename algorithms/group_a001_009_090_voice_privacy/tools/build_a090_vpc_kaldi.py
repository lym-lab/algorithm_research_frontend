"""按 VPC 2022/2024 协议组织 a090 的真实 Kaldi 数据目录（LibriSpeech + VCTK）。

适配服务器已下载的：
  - VCTK:        /opt/e2e-repro/data/src/vctk  (支持 arampacha/vctk_22kHz 与官方 VCTK 0.92 布局)
  - LibriSpeech: /opt/e2e-repro/data/src/LibriSpeech (优先 dev-clean/test-clean，缺失时从 train-clean-100 划分说话人互斥集)

输出目录（供 run_anonymization.py 与 run_evaluation.py 直接读取）：
  libri_{dev,test}_{enrolls,trials_f,trials_m}
  vctk_{dev,test}_{enrolls,trials_f_all,trials_f_common,trials_f,trials_m_all,trials_m_common,trials_m}

每个目录包含 VPC / prepare_evaluation_data 所需的全部文件：
  wav.scp, utt2spk, spk2utt, spk2gender, text, utt2dur, enrolls(仅 enrolls) / trials(仅 trials)

用法：
  # 快速子集（适合 8 vCPU CPU 跑通全量 VPC 评测，含真实非 NaN EER）
  /opt/e2e-a090-venv/bin/python tools/build_a090_vpc_kaldi.py \\
      --out /opt/e2e/third_party/data/vpc_data --spks-per-gender 5 --enroll-utts 5 --max-common 5 --max-diverse 10

  # 完整 VPC 协议（15F+15M dev / 15F+15M test，全量音频）
  /opt/e2e-a090-venv/bin/python tools/build_a090_vpc_kaldi.py \\
      --out /opt/e2e/third_party/data/vpc_data --full

  # 仅校验已有 Kaldi 目录是否满足 run_evaluation.py 全部不变量
  /opt/e2e-a090-venv/bin/python tools/build_a090_vpc_kaldi.py --validate /opt/e2e/third_party/data/vpc_data
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]

# VCTK 0.92 官方 speaker-info.txt 性别表（作为 arampacha/vctk_22kHz 缺 speaker-info.txt 时的兜底）
VCTK_GENDERS_BUILTIN: dict[str, str] = {
    "p225": "f", "p226": "m", "p227": "m", "p228": "f", "p229": "f", "p230": "f", "p231": "f",
    "p232": "m", "p233": "f", "p234": "f", "p236": "f", "p237": "m", "p238": "f", "p239": "f",
    "p240": "f", "p241": "m", "p243": "m", "p244": "f", "p245": "m", "p246": "m", "p247": "m",
    "p248": "f", "p249": "f", "p250": "f", "p251": "m", "p252": "m", "p253": "f", "p254": "m",
    "p255": "m", "p256": "m", "p257": "f", "p258": "m", "p259": "m", "p260": "m", "p261": "f",
    "p262": "f", "p263": "m", "p264": "f", "p265": "f", "p266": "f", "p267": "f", "p268": "f",
    "p269": "f", "p270": "m", "p271": "m", "p272": "m", "p273": "m", "p274": "m", "p275": "m",
    "p276": "f", "p277": "f", "p278": "m", "p279": "m", "p280": "f", "p281": "m", "p282": "f",
    "p283": "f", "p284": "m", "p285": "m", "p286": "m", "p287": "m", "p288": "f", "p292": "m",
    "p293": "f", "p294": "f", "p295": "f", "p297": "f", "p298": "m", "p299": "f", "p300": "f",
    "p301": "f", "p302": "m", "p303": "f", "p304": "m", "p305": "f", "p306": "f", "p307": "f",
    "p308": "f", "p310": "f", "p311": "m", "p312": "f", "p313": "f", "p314": "f", "p315": "m",
    "p316": "m", "p317": "f", "p318": "f", "p323": "f", "p326": "m", "p329": "f", "p330": "f",
    "p333": "f", "p334": "m", "p335": "f", "p336": "f", "p339": "f", "p340": "f", "p341": "f",
    "p343": "f", "p345": "m", "p347": "m", "p351": "f", "p360": "m", "p361": "f", "p362": "f",
    "p363": "m", "p364": "m", "p374": "m", "p376": "m", "s5": "f",
}

# VPC 2022/2024 标准 VCTK dev/test 说话人划分（各 15F + 15M，完全互斥）
VPC_VCTK_DEV_F = [
    "p225", "p228", "p229", "p230", "p231", "p233", "p236", "p239",
    "p240", "p244", "p248", "p249", "p250", "p253", "p257",
]
VPC_VCTK_DEV_M = [
    "p226", "p227", "p232", "p243", "p254", "p256", "p258", "p259",
    "p270", "p273", "p274", "p278", "p279", "p286", "p287",
]
VPC_VCTK_TEST_F = [
    "p261", "p262", "p264", "p265", "p266", "p267", "p268", "p269",
    "p276", "p277", "p280", "p282", "p283", "p288", "p294",
]
VPC_VCTK_TEST_M = [
    "p245", "p246", "p247", "p251", "p252", "p255", "p260", "p263",
    "p271", "p272", "p275", "p281", "p284", "p285", "p292",
]

_VCTK_STEM_RE = re.compile(r"^([ps]\d+)_(\d+)(?:_mic(\d+))?$", re.IGNORECASE)


@dataclass
class Utt:
    utt_id: str
    spk: str
    gender: str  # 'f' or 'm'
    path: Path
    text: str
    dur: float
    utt_num: int = 0  # VCTK 句子号（1..24 为 common，>=25 为 diverse）


def audio_duration(path: Path) -> float:
    info = sf.info(str(path))
    return float(info.duration)


def parse_vctk_speaker_info(vctk_dir: Path) -> dict[str, str]:
    genders = dict(VCTK_GENDERS_BUILTIN)
    for cand in vctk_dir.rglob("speaker-info.txt"):
        for line in cand.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.strip().split()
            if len(parts) >= 3 and parts[0].lower() != "id":
                spk = parts[0]
                if not spk.lower().startswith(("p", "s")):
                    spk = f"p{spk}"
                g = parts[2].lower()
                if g in ("f", "m"):
                    genders[spk] = g
        break
    return genders


def index_vctk_texts(vctk_dir: Path) -> dict[str, str]:
    texts: dict[str, str] = {}
    for txt_path in vctk_dir.rglob("*.txt"):
        name = txt_path.name.lower()
        if "speaker" in name or "readme" in name or "license" in name:
            continue
        m = _VCTK_STEM_RE.match(txt_path.stem)
        if not m:
            continue
        key = f"{m.group(1)}_{m.group(2)}"
        try:
            t = txt_path.read_text(encoding="utf-8", errors="ignore").strip()
            if t:
                texts[key] = re.sub(r"\s+", " ", t)
        except OSError:
            continue
    return texts


def scan_vctk(vctk_dir: Path) -> dict[str, list[Utt]]:
    """扫描 VCTK 目录，返回 spk -> sorted list[Utt]。自动跳过 mic2 重复文件。"""
    genders = parse_vctk_speaker_info(vctk_dir)
    texts = index_vctk_texts(vctk_dir)
    by_spk: dict[str, dict[int, tuple[int, Path, str]]] = defaultdict(dict)

    for ext in ("*.wav", "*.flac"):
        for p in vctk_dir.rglob(ext):
            m = _VCTK_STEM_RE.match(p.stem)
            if not m:
                continue
            spk = m.group(1)
            utt_num = int(m.group(2))
            mic = int(m.group(3)) if m.group(3) else 1
            # 若同一句有 mic1 和 mic2，优先保留 mic1（VPC 标准）
            prev = by_spk[spk].get(utt_num)
            if prev is not None and prev[0] <= mic:
                continue
            base_key = f"{spk}_{m.group(2)}"
            by_spk[spk][utt_num] = (mic, p.resolve(), texts.get(base_key, ""))

    out: dict[str, list[Utt]] = {}
    for spk, utt_map in sorted(by_spk.items()):
        gender = genders.get(spk)
        if gender not in ("f", "m"):
            continue
        items: list[Utt] = []
        for utt_num, (_mic, path, txt) in sorted(utt_map.items()):
            utt_id = f"{spk}_{utt_num:03d}"
            try:
                dur = audio_duration(path)
            except Exception:  # noqa: BLE001
                continue
            if dur < 0.3:
                continue
            items.append(Utt(utt_id=utt_id, spk=spk, gender=gender, path=path,
                             text=txt or "placeholder", dur=dur, utt_num=utt_num))
        if items:
            out[spk] = items
    return out


def parse_libri_speakers(libri_dir: Path) -> dict[str, str]:
    genders: dict[str, str] = {}
    for cand in libri_dir.rglob("SPEAKERS.TXT"):
        for line in cand.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line or line.startswith(";"):
                continue
            parts = [x.strip() for x in line.split("|")]
            if len(parts) >= 2 and parts[0].isdigit():
                g = parts[1].lower()
                if g in ("f", "m"):
                    genders[parts[0]] = g
    return genders


def scan_libri_split(split_dir: Path, genders: dict[str, str]) -> dict[str, list[Utt]]:
    """扫描 LibriSpeech 单个子集（如 dev-clean / test-clean / train-clean-100）。"""
    if not split_dir.is_dir():
        return {}
    texts: dict[str, str] = {}
    for tf in split_dir.rglob("*.trans.txt"):
        for line in tf.read_text(encoding="utf-8", errors="ignore").splitlines():
            p = line.strip().split(" ", 1)
            if len(p) == 2:
                texts[p[0]] = p[1].strip()

    by_spk: dict[str, list[Utt]] = defaultdict(list)
    for p in sorted(split_dir.rglob("*.flac")):
        utt_id = p.stem
        spk = utt_id.split("-")[0]
        gender = genders.get(spk)
        if gender not in ("f", "m"):
            # 无 SPEAKERS.TXT 时按说话人 ID 奇偶确定性分配（仅兜底）
            gender = "f" if (int(spk) % 2 == 0 if spk.isdigit() else True) else "m"
        try:
            dur = audio_duration(p)
        except Exception:  # noqa: BLE001
            continue
        if dur < 0.3:
            continue
        by_spk[spk].append(Utt(utt_id=utt_id, spk=spk, gender=gender, path=p.resolve(),
                               text=texts.get(utt_id, "placeholder"), dur=dur))
    return dict(by_spk)


def write_kaldi_dir(out_dir: Path, utts: list[Utt], *,
                    is_enrolls: bool = False,
                    enroll_spks: list[str] | None = None) -> None:
    """写一个标准 VPC Kaldi 目录。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    utts = sorted(utts, key=lambda u: u.utt_id)
    with open(out_dir / "wav.scp", "w", encoding="utf-8") as f:
        for u in utts:
            f.write(f"{u.utt_id} {u.path}\n")
    with open(out_dir / "utt2spk", "w", encoding="utf-8") as f:
        for u in utts:
            f.write(f"{u.utt_id} {u.spk}\n")
    spk_to_utts: dict[str, list[str]] = defaultdict(list)
    spk_to_gender: dict[str, str] = {}
    for u in utts:
        spk_to_utts[u.spk].append(u.utt_id)
        spk_to_gender[u.spk] = u.gender
    with open(out_dir / "spk2utt", "w", encoding="utf-8") as f:
        for spk in sorted(spk_to_utts):
            f.write(f"{spk} " + " ".join(sorted(spk_to_utts[spk])) + "\n")
    with open(out_dir / "spk2gender", "w", encoding="utf-8") as f:
        for spk in sorted(spk_to_gender):
            f.write(f"{spk} {spk_to_gender[spk]}\n")
    with open(out_dir / "text", "w", encoding="utf-8") as f:
        for u in utts:
            f.write(f"{u.utt_id} {u.text}\n")
    with open(out_dir / "utt2dur", "w", encoding="utf-8") as f:
        for u in utts:
            f.write(f"{u.utt_id} {u.dur:.3f}\n")

    if is_enrolls:
        with open(out_dir / "enrolls", "w", encoding="utf-8") as f:
            for u in utts:
                f.write(f"{u.utt_id}\n")
    else:
        assert enroll_spks is not None
        enr_sorted = sorted(set(enroll_spks))
        with open(out_dir / "trials", "w", encoding="utf-8") as f:
            for u in utts:
                for spk in enr_sorted:
                    lab = "target" if spk == u.spk else "nontarget"
                    f.write(f"{spk} {u.utt_id} {lab}\n")


def _pick_speakers(pool: dict[str, list[Utt]], preferred: list[str], gender: str,
                   count: int, exclude: set[str], min_utts: int) -> list[str]:
    eligible = {s for s, us in pool.items()
                if s not in exclude and us and us[0].gender == gender and len(us) >= min_utts}
    picked = [s for s in preferred if s in eligible]
    if count > 0:
        picked = picked[:count]
    if len(picked) < count or count == 0:
        rest = sorted(eligible - set(picked))
        if count > 0:
            picked.extend(rest[: max(0, count - len(picked))])
        else:
            picked.extend(rest)
    return picked


def build_vctk_vpc(vctk_pool: dict[str, list[Utt]], out_root: Path, *,
                   spks_per_gender: int, enroll_utts: int,
                   max_common: int, max_diverse: int, seed: int) -> dict:
    rng = random.Random(seed)
    used: set[str] = set()
    meta: dict = {}
    min_req = enroll_utts + 2  # 至少够分 enroll + trial

    plan = [
        ("dev", VPC_VCTK_DEV_F, VPC_VCTK_DEV_M),
        ("test", VPC_VCTK_TEST_F, VPC_VCTK_TEST_M),
    ]
    for split, pref_f, pref_m in plan:
        spks_f = _pick_speakers(vctk_pool, pref_f, "f", spks_per_gender, used, min_req)
        used.update(spks_f)
        spks_m = _pick_speakers(vctk_pool, pref_m, "m", spks_per_gender, used, min_req)
        used.update(spks_m)
        if len(spks_f) < 2 or len(spks_m) < 2:
            raise RuntimeError(f"vctk_{split} 说话人不足（至少每性别 2 人才能构造 target+nontarget）: "
                               f"F={len(spks_f)} M={len(spks_m)}")

        enrolls_all: list[Utt] = []
        trials_by_g: dict[str, dict[str, list[Utt]]] = {
            "f": {"common": [], "diverse": []},
            "m": {"common": [], "diverse": []},
        }
        enr_spks_by_g = {"f": spks_f, "m": spks_m}

        for g, spks in (("f", spks_f), ("m", spks_m)):
            for spk in spks:
                utts = vctk_pool[spk]
                common = [u for u in utts if 1 <= u.utt_num <= 24]
                diverse = [u for u in utts if u.utt_num >= 25]
                # 若某种数据没有 001..024 编号，退化按比例拆
                if not common:
                    common = utts[: max(2, min(10, len(utts) // 5))]
                    diverse = utts[len(common):]
                div_shuf = list(diverse)
                rng.shuffle(div_shuf)
                n_enr = min(enroll_utts, max(1, len(div_shuf) - 1))
                enr = sorted(div_shuf[:n_enr], key=lambda u: u.utt_id)
                div_tr = sorted(div_shuf[n_enr:], key=lambda u: u.utt_id)
                com_tr = sorted(common, key=lambda u: u.utt_id)
                if max_common > 0:
                    com_tr = com_tr[:max_common]
                if max_diverse > 0:
                    div_tr = div_tr[:max_diverse]
                enrolls_all.extend(enr)
                trials_by_g[g]["common"].extend(com_tr)
                trials_by_g[g]["diverse"].extend(div_tr)

        write_kaldi_dir(out_root / f"vctk_{split}_enrolls", enrolls_all, is_enrolls=True)
        for g in ("f", "m"):
            com = trials_by_g[g]["common"]
            div = trials_by_g[g]["diverse"]
            both = sorted(com + div, key=lambda u: u.utt_id)
            write_kaldi_dir(out_root / f"vctk_{split}_trials_{g}_common", com, enroll_spks=enr_spks_by_g[g])
            write_kaldi_dir(out_root / f"vctk_{split}_trials_{g}", div, enroll_spks=enr_spks_by_g[g])
            write_kaldi_dir(out_root / f"vctk_{split}_trials_{g}_all", both, enroll_spks=enr_spks_by_g[g])

        meta[f"vctk_{split}"] = {
            "speakers_f": spks_f, "speakers_m": spks_m,
            "n_enrolls": len(enrolls_all),
            "n_trials_f_common": len(trials_by_g["f"]["common"]),
            "n_trials_f_diverse": len(trials_by_g["f"]["diverse"]),
            "n_trials_m_common": len(trials_by_g["m"]["common"]),
            "n_trials_m_diverse": len(trials_by_g["m"]["diverse"]),
        }
    return meta


def build_libri_vpc(libri_dir: Path, out_root: Path, *,
                    spks_per_gender: int, enroll_utts: int,
                    max_trials_per_spk: int, seed: int) -> dict:
    rng = random.Random(seed + 100)
    genders = parse_libri_speakers(libri_dir)
    dev_pool = scan_libri_split(libri_dir / "dev-clean", genders)
    test_pool = scan_libri_split(libri_dir / "test-clean", genders)
    train100_pool = scan_libri_split(libri_dir / "train-clean-100", genders)

    min_req = enroll_utts + 2
    used: set[str] = set()
    meta: dict = {}

    def _has_enough(pool: dict[str, list[Utt]]) -> bool:
        nf = sum(1 for us in pool.values() if us and us[0].gender == "f" and len(us) >= min_req)
        nm = sum(1 for us in pool.values() if us and us[0].gender == "m" and len(us) >= min_req)
        return nf >= 2 and nm >= 2

    for split, preferred_pool, src_name in (
        ("dev", dev_pool, "dev-clean"),
        ("test", test_pool, "test-clean"),
    ):
        if _has_enough(preferred_pool):
            pool = preferred_pool
            provenance = src_name
        elif _has_enough(train100_pool):
            pool = train100_pool
            provenance = "train-clean-100 (fallback: dev-clean/test-clean incomplete)"
        else:
            raise RuntimeError(f"LibriSpeech {split} 没有足够的多说话人数据（检查 {libri_dir}）")

        spks_f = _pick_speakers(pool, [], "f", spks_per_gender, used, min_req)
        used.update(spks_f)
        spks_m = _pick_speakers(pool, [], "m", spks_per_gender, used, min_req)
        used.update(spks_m)
        if len(spks_f) < 2 or len(spks_m) < 2:
            raise RuntimeError(f"libri_{split} 说话人不足: F={len(spks_f)} M={len(spks_m)}")

        enrolls_all: list[Utt] = []
        trials_by_g: dict[str, list[Utt]] = {"f": [], "m": []}
        enr_spks_by_g = {"f": spks_f, "m": spks_m}

        for g, spks in (("f", spks_f), ("m", spks_m)):
            for spk in spks:
                utts = list(pool[spk])
                rng.shuffle(utts)
                n_enr = min(enroll_utts, max(1, len(utts) - 1))
                enr = sorted(utts[:n_enr], key=lambda u: u.utt_id)
                tr = sorted(utts[n_enr:], key=lambda u: u.utt_id)
                if max_trials_per_spk > 0:
                    tr = tr[:max_trials_per_spk]
                enrolls_all.extend(enr)
                trials_by_g[g].extend(tr)

        write_kaldi_dir(out_root / f"libri_{split}_enrolls", enrolls_all, is_enrolls=True)
        for g in ("f", "m"):
            write_kaldi_dir(out_root / f"libri_{split}_trials_{g}", trials_by_g[g], enroll_spks=enr_spks_by_g[g])

        meta[f"libri_{split}"] = {
            "source": provenance,
            "speakers_f": spks_f, "speakers_m": spks_m,
            "n_enrolls": len(enrolls_all),
            "n_trials_f": len(trials_by_g["f"]),
            "n_trials_m": len(trials_by_g["m"]),
        }
    return meta


def validate_vpc_dir(vpc_dir: Path) -> list[str]:
    """校验 VPC Kaldi 目录的全部不变量，防止 run_evaluation.py 报缺文件或 EER=NaN。"""
    errors: list[str] = []

    def _read_kv(p: Path) -> dict[str, str]:
        d = {}
        for line in p.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split(" ", 1)
            if len(parts) == 2:
                d[parts[0]] = parts[1]
        return d

    required_base = ("wav.scp", "utt2spk", "spk2utt", "spk2gender", "text", "utt2dur")
    datasets = [
        ("libri_dev", ["trials_f", "trials_m"]),
        ("libri_test", ["trials_f", "trials_m"]),
        ("vctk_dev", ["trials_f_all", "trials_f_common", "trials_f", "trials_m_all", "trials_m_common", "trials_m"]),
        ("vctk_test", ["trials_f_all", "trials_f_common", "trials_f", "trials_m_all", "trials_m_common", "trials_m"]),
    ]

    for prefix, trial_subs in datasets:
        enr_dir = vpc_dir / f"{prefix}_enrolls"
        if not enr_dir.is_dir():
            errors.append(f"missing dir: {enr_dir}")
            continue
        for fn in (*required_base, "enrolls"):
            if not (enr_dir / fn).is_file():
                errors.append(f"missing file: {enr_dir / fn}")
        if not (enr_dir / "spk2utt").is_file() or not (enr_dir / "wav.scp").is_file():
            continue
        enr_spks = set(_read_kv(enr_dir / "spk2utt"))
        enr_utts = set(_read_kv(enr_dir / "wav.scp"))

        sub_utts: dict[str, set[str]] = {}
        for sub in trial_subs:
            td = vpc_dir / f"{prefix}_{sub}"
            if not td.is_dir():
                errors.append(f"missing dir: {td}")
                continue
            for fn in (*required_base, "trials"):
                if not (td / fn).is_file():
                    errors.append(f"missing file: {td / fn}")
            if not (td / "trials").is_file() or not (td / "wav.scp").is_file():
                continue
            wav_map = _read_kv(td / "wav.scp")
            sub_utts[sub] = set(wav_map)
            overlap = enr_utts & sub_utts[sub]
            if overlap:
                errors.append(f"{td.name}: {len(overlap)} utts overlap with enrolls")
            n_pos = n_neg = 0
            for line in (td / "trials").read_text(encoding="utf-8").splitlines():
                p = line.strip().split()
                if len(p) != 3:
                    errors.append(f"{td.name}/trials: bad line {line!r}")
                    break
                spk, utt, lab = p
                if spk not in enr_spks:
                    errors.append(f"{td.name}/trials: unknown enroll_spk {spk}")
                    break
                if utt not in wav_map:
                    errors.append(f"{td.name}/trials: unknown trial_utt {utt}")
                    break
                if lab == "target":
                    n_pos += 1
                elif lab == "nontarget":
                    n_neg += 1
                else:
                    errors.append(f"{td.name}/trials: invalid label {lab!r} (must be target/nontarget)")
                    break
            if n_pos == 0 or n_neg == 0:
                errors.append(f"{td.name}/trials: degenerate target={n_pos} nontarget={n_neg} (EER would be NaN)")

        # VCTK 必须满足 _all == _common ∪ diverse
        if prefix.startswith("vctk"):
            for g in ("f", "m"):
                k_all, k_com, k_div = f"trials_{g}_all", f"trials_{g}_common", f"trials_{g}"
                if k_all in sub_utts and k_com in sub_utts and k_div in sub_utts:
                    if sub_utts[k_all] != (sub_utts[k_com] | sub_utts[k_div]):
                        errors.append(f"{prefix}_{k_all}: utt set != {k_com} U {k_div}")
    return errors


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vctk-dir", default=str(ROOT / "data" / "src" / "vctk"))
    ap.add_argument("--libri-dir", default=str(ROOT / "data" / "src" / "LibriSpeech"))
    ap.add_argument("--out", default="/opt/e2e/third_party/data/vpc_data")
    ap.add_argument("--full", action="store_true", help="完整 VPC 规模（每性别 15 说话人，不截断 trial 音频）")
    ap.add_argument("--spks-per-gender", type=int, default=5, help="每性别说话人数（--full 时覆盖为 15）")
    ap.add_argument("--enroll-utts", type=int, default=5, help="每说话人 enroll 条数（--full 时覆盖为 10）")
    ap.add_argument("--max-common", type=int, default=6, help="VCTK 每说话人 common 条数上限（0=全部）")
    ap.add_argument("--max-diverse", type=int, default=10, help="VCTK 每说话人 diverse 条数上限（0=全部）")
    ap.add_argument("--max-libri-trials", type=int, default=12, help="LibriSpeech 每说话人 trial 条数上限（0=全部）")
    ap.add_argument("--seed", type=int, default=20251214)
    ap.add_argument("--validate", default="", help="仅校验指定 vpc_data 目录")
    args = ap.parse_args()

    if args.validate:
        errs = validate_vpc_dir(Path(args.validate))
        if errs:
            print("VALIDATION FAILED:")
            for e in errs:
                print("  -", e)
            return 1
        print(f"VALIDATION PASSED: {args.validate}")
        return 0

    spks_g = 15 if args.full else args.spks_per_gender
    enr_n = 10 if args.full else args.enroll_utts
    max_com = 0 if args.full else args.max_common
    max_div = 0 if args.full else args.max_diverse
    max_lib = 0 if args.full else args.max_libri_trials

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    summary = {"full": args.full, "seed": args.seed}
    vctk_path = Path(args.vctk_dir)
    if vctk_path.is_dir():
        vctk_pool = scan_vctk(vctk_path)
        print(f"[vctk] scanned {len(vctk_pool)} speakers, {sum(len(v) for v in vctk_pool.values())} utts")
        summary.update(build_vctk_vpc(
            vctk_pool, out_root,
            spks_per_gender=spks_g, enroll_utts=enr_n,
            max_common=max_com, max_diverse=max_div, seed=args.seed,
        ))
    else:
        print(f"[warn] VCTK 目录不存在: {vctk_path}")

    libri_path = Path(args.libri_dir)
    if libri_path.is_dir():
        summary.update(build_libri_vpc(
            libri_path, out_root,
            spks_per_gender=spks_g, enroll_utts=enr_n,
            max_trials_per_spk=max_lib, seed=args.seed,
        ))
    else:
        print(f"[warn] LibriSpeech 目录不存在: {libri_path}")

    (out_root / "vpc_build_manifest.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    errs = validate_vpc_dir(out_root)
    if errs:
        print("POST-BUILD VALIDATION WARNINGS/ERRORS:")
        for e in errs:
            print("  -", e)
        return 1
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"ALL VALIDATED -> {out_root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
