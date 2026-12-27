"""BX-3C / BX-5 / BX-7：a090 中英混说 CSP（Code-Switching Points）统计、Oracle Gold 误差拆解与 CS-Guard-Anon 评测。

功能：
1. 纯文本离线模式（`--gold-text` + `--anon-text` [+ `--asr-text`]）：秒级统计 CSP / 清零率 / EN-Recall / MER；
2. 端到端运行模式（`--kaldi-dir` 和/或 `--wild-manifest`，`--run-modes standard,cs_enhance,oracle_gold`）：
   - `standard`: 标准 `A090Engine(lang="cs")`，关闭 `A090_CS_ENHANCE`；
   - `cs_enhance`: 开启 `A090_CS_ENHANCE=1`（L4 `CS-Guard-Anon` 双语防意译 Prompt 引导解码）；
   - `oracle_gold`: 直接把真实文本 `gold_text` 喂给 `A090Engine.run(audio, text=gold_text)`，剥离前端 ASR vs 后端 LID+TTS 误差；
   - 自动计算并保存 `l4_a090_cs_guard.json`、Oracle 误差正交拆解、以及可视化图 B3 (`l4_a090_cs_guard.png`)。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# 匹配单个中文汉字或英文词（含 V100 / zero-shot / don't 等带数字连字符的技术词，忽略纯阿拉伯数字与标点）
_TOKEN_RE = re.compile(r"[\u4e00-\u9fff]|[A-Za-z][A-Za-z0-9'\-]*")


def tokenize_mixed(text: str) -> list[tuple[str, str]]:
    """返回词元序列：[('ZH', '今'), ('ZH', '天'), ('EN', 'v100'), ...]。"""
    out: list[tuple[str, str]] = []
    for m in _TOKEN_RE.finditer(text or ""):
        tok = m.group(0)
        if "\u4e00" <= tok[0] <= "\u9fff":
            out.append(("ZH", tok))
        else:
            out.append(("EN", tok.lower()))
    return out


def tokenize_lang_blocks(text: str) -> list[tuple[str, list[str]]]:
    """合并相邻同语种词元为交替语种块：[('ZH', ['今','天']), ('EN', ['v100']), ...]。"""
    blocks: list[tuple[str, list[str]]] = []
    for lang, tok in tokenize_mixed(text):
        if blocks and blocks[-1][0] == lang:
            blocks[-1][1].append(tok)
        else:
            blocks.append((lang, [tok]))
    return blocks


def compute_csp(text: str) -> int:
    """语码转换点数 CSP(L) = sum I(l_k != l_{k+1})；单语或空句为 0。"""
    blocks = tokenize_lang_blocks(text)
    return max(0, len(blocks) - 1)


def extract_en_tokens(text: str) -> list[str]:
    """提取所有英文词元（小写），用于计算 EN-Token Recall。"""
    return [tok for lang, tok in tokenize_mixed(text) if lang == "EN"]


def mixed_error_rate(ref: str, hyp: str) -> float:
    """中文字 + 英文词混合编辑距离错误率（MER）。"""
    r = [tok for _, tok in tokenize_mixed(ref)]
    h = [tok for _, tok in tokenize_mixed(hyp)]
    if not r:
        return 0.0 if not h else 1.0
    n, m = len(r), len(h)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        ri = r[i - 1]
        for j in range(1, m + 1):
            cur = dp[j]
            cost = 0 if ri == h[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return float(dp[m] / n)


def en_token_recall(ref: str, hyp: str) -> tuple[int, int]:
    """返回 (命中的英文词计数, 参考句英文词总数)（按多重集交集计数，防止重复词虚高）。"""
    rc = Counter(extract_en_tokens(ref))
    hc = Counter(extract_en_tokens(hyp))
    total = sum(rc.values())
    hit = sum(min(cnt, hc[k]) for k, cnt in rc.items())
    return hit, total


def summarize_cs_records(records: list[dict]) -> dict:
    """对单模式下的样本列表计算全套混说硬指标。"""
    if not records:
        return {"n": 0}
    csp_orig = [compute_csp(r.get("gold", "")) for r in records]
    csp_asr = [compute_csp(r.get("asr", "")) for r in records]
    csp_anon = [compute_csp(r.get("anon_asr", "")) for r in records]
    mers = [mixed_error_rate(r.get("gold", ""), r.get("anon_asr", "")) for r in records]
    asr_mers = [mixed_error_rate(r.get("gold", ""), r.get("asr", "")) for r in records]

    mixed_idx = [i for i, c in enumerate(csp_orig) if c >= 1]
    n_mixed = len(mixed_idx)
    sum_csp_orig = sum(csp_orig[i] for i in mixed_idx)
    sum_csp_ret = sum(min(csp_anon[i], csp_orig[i]) for i in mixed_idx)
    sum_csp_asr_ret = sum(min(csp_asr[i], csp_orig[i]) for i in mixed_idx)

    zero_anon = sum(1 for i in mixed_idx if csp_anon[i] == 0)
    zero_asr = sum(1 for i in mixed_idx if csp_asr[i] == 0)

    en_hits, en_tot = 0, 0
    en_asr_hits = 0
    for r in records:
        h, t = en_token_recall(r.get("gold", ""), r.get("anon_asr", ""))
        ha, _ = en_token_recall(r.get("gold", ""), r.get("asr", ""))
        en_hits += h
        en_asr_hits += ha
        en_tot += t

    secs_vals = [float(r["secs"]) for r in records if r.get("secs") is not None and np.isfinite(r["secs"])]
    return {
        "n": len(records),
        "n_mixed": n_mixed,
        "csp_orig_mean": round(float(np.mean(csp_orig)), 4),
        "csp_asr_mean": round(float(np.mean(csp_asr)), 4),
        "csp_anon_mean": round(float(np.mean(csp_anon)), 4),
        "csp_retention": round(float(sum_csp_ret / max(1, sum_csp_orig)), 4),
        "csp_asr_retention": round(float(sum_csp_asr_ret / max(1, sum_csp_orig)), 4),
        "csp_zero_rate": round(float(zero_anon / max(1, n_mixed)), 4),
        "csp_asr_zero_rate": round(float(zero_asr / max(1, n_mixed)), 4),
        "en_token_recall": round(float(en_hits / max(1, en_tot)), 4),
        "en_token_asr_recall": round(float(en_asr_hits / max(1, en_tot)), 4),
        "en_token_total": int(en_tot),
        "mer": round(float(np.mean(mers)), 4),
        "asr_mer": round(float(np.mean(asr_mers)), 4),
        "secs_mean": round(float(np.mean(secs_vals)), 4) if secs_vals else None,
        "asv_reject_cal_03706": (
            round(float(np.mean([1.0 if s < 0.3706 else 0.0 for s in secs_vals])), 4) if secs_vals else None
        ),
    }


def compute_oracle_breakdown(std_summary: dict, oracle_summary: dict) -> dict:
    """BX-5：将总混说丢失误差正交分解为后端 LID+TTS 误差与前端 Whisper 误差。"""
    c_o = float(std_summary.get("csp_orig_mean", 0.0))
    c_std = float(std_summary.get("csp_anon_mean", 0.0))
    c_ora = float(oracle_summary.get("csp_anon_mean", 0.0))
    total_loss = c_o - c_std
    backend_loss = c_o - c_ora
    frontend_loss = c_ora - c_std
    return {
        "csp_orig_mean": round(c_o, 4),
        "csp_std_mean": round(c_std, 4),
        "csp_oracle_mean": round(c_ora, 4),
        "delta_csp_total": round(total_loss, 4),
        "delta_csp_backend_lid_tts": round(backend_loss, 4),
        "delta_csp_frontend_asr": round(frontend_loss, 4),
        "frontend_asr_share": round(frontend_loss / total_loss, 4) if abs(total_loss) > 1e-6 else None,
        "backend_tts_share": round(backend_loss / total_loss, 4) if abs(total_loss) > 1e-6 else None,
    }


def _read_kaldi_map(path: str) -> dict[str, str]:
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(None, 1)
            if len(parts) == 2:
                out[parts[0]] = parts[1]
            elif len(parts) == 1:
                out[parts[0]] = ""
    return out


def _load_items(kaldi_dir: str, wild_manifest: str, limit: int) -> list[dict]:
    items: list[dict] = []
    if kaldi_dir and os.path.isdir(kaldi_dir):
        wav_scp = _read_kaldi_map(os.path.join(kaldi_dir, "wav.scp"))
        txt_path = os.path.join(kaldi_dir, "text")
        texts = _read_kaldi_map(txt_path) if os.path.exists(txt_path) else {}
        mixed_keys = [u for u in sorted(wav_scp) if compute_csp(texts.get(u, "")) >= 1]
        pick = mixed_keys[:limit] if limit > 0 else mixed_keys
        for u in pick:
            items.append({"id": u, "source": "kaldi", "wav": wav_scp[u], "gold": texts.get(u, "")})
    if wild_manifest and os.path.exists(wild_manifest):
        from src.core.io import read_manifest

        rows = read_manifest(wild_manifest)
        for i, r in enumerate(rows[: limit if limit > 0 else len(rows)]):
            p = r["path"] if os.path.isabs(r["path"]) else os.path.join(ROOT, r["path"])
            items.append({
                "id": r.get("id", f"wild_{i:02d}"),
                "source": "wild",
                "wav": p,
                "gold": r.get("text", ""),
            })
    return items


def _plot_b3(out_png: str, mode_summaries: dict[str, dict], breakdown: dict | None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "SimHei", "Microsoft YaHei", "Arial"]
    plt.rcParams["axes.unicode_minus"] = False

    modes = [m for m in ("standard", "cs_enhance", "oracle_gold") if m in mode_summaries]
    if not modes:
        return
    labels_map = {
        "standard": "G0: Standard\nGANmulti",
        "cs_enhance": "G1: CS-Guard-Anon\n(Ours)",
        "oracle_gold": "G2: Oracle Gold\n(Upper Bound)",
    }

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), constrained_layout=True)
    x = np.arange(len(modes))
    w = 0.24
    ret = [mode_summaries[m]["csp_retention"] * 100 for m in modes]
    enr = [mode_summaries[m]["en_token_recall"] * 100 for m in modes]
    zr = [mode_summaries[m]["csp_zero_rate"] * 100 for m in modes]

    axes[0].bar(x - w, ret, width=w, label="CSP Retention (% ↑)", color="#3b82f6")
    axes[0].bar(x, enr, width=w, label="EN-Token Recall (% ↑)", color="#10b981")
    axes[0].bar(x + w, zr, width=w, label="CSP Zero Rate (% ↓)", color="#ef4444")
    for xi, v1, v2, v3 in zip(x, ret, enr, zr):
        axes[0].text(xi - w, v1 + 1.5, f"{v1:.1f}", ha="center", fontsize=8)
        axes[0].text(xi, v2 + 1.5, f"{v2:.1f}", ha="center", fontsize=8)
        axes[0].text(xi + w, v3 + 1.5, f"{v3:.1f}", ha="center", fontsize=8)
    axes[0].set_xticks(x, [labels_map[m] for m in modes])
    axes[0].set_ylim(0, 112)
    axes[0].set_ylabel("Percentage (%)")
    axes[0].set_title("a090 Code-Switching Preservation: Standard vs CS-Guard vs Oracle")
    axes[0].grid(axis="y", ls=":", alpha=0.5)
    axes[0].legend(fontsize=8)

    if breakdown and breakdown.get("delta_csp_total", 0) > 0:
        parts = [
            max(0.0, float(breakdown["delta_csp_frontend_asr"])),
            max(0.0, float(breakdown["delta_csp_backend_lid_tts"])),
        ]
        plabels = [
            f"Frontend Whisper ASR\n({(breakdown['frontend_asr_share'] or 0)*100:.1f}%)",
            f"Backend LID + Toucan TTS\n({(breakdown['backend_tts_share'] or 0)*100:.1f}%)",
        ]
        axes[1].bar(plabels, parts, color=["#f59e0b", "#6366f1"], width=0.5)
        for i, v in enumerate(parts):
            axes[1].text(i, v + 0.03, f"ΔCSP = {v:.2f}", ha="center", fontsize=9)
        axes[1].set_ylabel("Lost Code-Switching Points (ΔCSP)")
        axes[1].set_title("BX-5 Cascaded CSP Loss Attribution (Oracle Breakdown)")
        axes[1].grid(axis="y", ls=":", alpha=0.5)
    else:
        mers = [mode_summaries[m]["mer"] * 100 for m in modes]
        axes[1].bar([labels_map[m] for m in modes], mers, color="#6366f1", width=0.45)
        for i, v in enumerate(mers):
            axes[1].text(i, v + 1.0, f"{v:.1f}%", ha="center", fontsize=9)
        axes[1].set_ylabel("Mixed Error Rate (MER % ↓)")
        axes[1].set_title("Mixed Error Rate Comparison")
        axes[1].grid(axis="y", ls=":", alpha=0.5)

    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    # 离线纯文本打分模式
    ap.add_argument("--gold-text", default="", help="可选：Kaldi 格式参考文本文件")
    ap.add_argument("--asr-text", default="", help="可选：Kaldi 格式前端 ASR 文本文件")
    ap.add_argument("--anon-text", default="", help="可选：Kaldi 格式匿名音频重转写文本文件")
    # 端到端运行模式
    ap.add_argument("--kaldi-dir", default="", help="Kaldi 数据集目录（含 wav.scp 与 text）")
    ap.add_argument("--wild-manifest", default="", help="自录中英混说 manifest JSONL（可选）")
    ap.add_argument("--run-modes", default="standard,cs_enhance,oracle_gold")
    ap.add_argument("--limit", type=int, default=50, help="每个来源最多评测条数（烟雾测试可填 2）")
    ap.add_argument("--seed", type=int, default=20251209)
    ap.add_argument("--save-audio-dir", default="", help="可选：保存各模式匿名化音频的目录")
    ap.add_argument("--out", default="results/bonus/l4_a090_cs_guard.json")
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 1) 离线纯文本模式
    if args.gold_text and args.anon_text:
        gold = _read_kaldi_map(args.gold_text)
        anon = _read_kaldi_map(args.anon_text)
        asr = _read_kaldi_map(args.asr_text) if args.asr_text else {}
        recs = []
        for u in sorted(gold):
            if u not in anon:
                continue
            recs.append({"id": u, "gold": gold[u], "asr": asr.get(u, ""), "anon_asr": anon[u]})
        summary = summarize_cs_records(recs)
        payload = {"mode": "offline_text", "summary": summary, "samples": recs}
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    # 2) 端到端运行模式
    items = _load_items(args.kaldi_dir, args.wild_manifest, args.limit)
    if not items:
        raise RuntimeError("未找到任何待测混说样本，请提供 --gold-text/--anon-text 或 --kaldi-dir/--wild-manifest")

    from src.core.io import load_audio, save_audio
    from src.plugins.a090.engine import A090Engine

    modes = [m.strip() for m in args.run_modes.split(",") if m.strip()]
    eng = A090Engine(lang="cs", cs_languages=["en", "zh"], seed=args.seed)
    eng.load()

    mode_summaries: dict[str, dict] = {}
    mode_samples: dict[str, list[dict]] = {}

    for mode in modes:
        recs = []
        print(f"=== [BX-5/7] mode={mode} (n={len(items)}) ===", flush=True)
        for idx, it in enumerate(items, 1):
            wav_in = load_audio(it["wav"], sr=16000)
            if mode == "oracle_gold":
                asr_txt = it["gold"]
                anon_audio, meta = eng.run(wav_in, text=it["gold"], language=None)
            elif mode == "cs_enhance":
                asr_txt = eng.transcribe(wav_in, language=None, cs_enhance=True)
                anon_audio, meta = eng.run(wav_in, text=asr_txt or it["gold"], language=None)
            else:
                asr_txt = eng.transcribe(wav_in, language=None, cs_enhance=False)
                anon_audio, meta = eng.run(wav_in, text=asr_txt or it["gold"], language=None)

            # 匿名音频统一用开启防意译的高保真评测转写器读取（消除评测器自身的翻译偏差）
            anon_txt = eng.transcribe(anon_audio, language=None, cs_enhance=True)
            if args.save_audio_dir:
                adir = Path(args.save_audio_dir) / mode
                adir.mkdir(parents=True, exist_ok=True)
                save_audio(str(adir / f"{it['id']}.wav"), anon_audio)

            rec = {
                "id": it["id"],
                "source": it["source"],
                "gold": it["gold"],
                "asr": asr_txt,
                "anon_asr": anon_txt,
                "csp_orig": compute_csp(it["gold"]),
                "csp_asr": compute_csp(asr_txt),
                "csp_anon": compute_csp(anon_txt),
                "mer": round(mixed_error_rate(it["gold"], anon_txt), 4),
                "secs": meta.get("secs_before_after"),
            }
            recs.append(rec)
            print(
                f"[{mode} {idx}/{len(items)}] id={it['id']} "
                f"CSP:{rec['csp_orig']}->{rec['csp_asr']}->{rec['csp_anon']} "
                f"MER={rec['mer']:.3f} SECS={rec['secs']}",
                flush=True,
            )
        mode_samples[mode] = recs
        mode_summaries[mode] = summarize_cs_records(recs)

    breakdown = None
    if "standard" in mode_summaries and "oracle_gold" in mode_summaries:
        breakdown = compute_oracle_breakdown(mode_summaries["standard"], mode_summaries["oracle_gold"])

    payload = {
        "n_items": len(items),
        "seed": args.seed,
        "modes": mode_summaries,
        "oracle_breakdown": breakdown,
        "samples": mode_samples,
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    _plot_b3(str(out_path.with_suffix(".png")), mode_summaries, breakdown)
    print(json.dumps({"modes": mode_summaries, "oracle_breakdown": breakdown}, ensure_ascii=False, indent=2))
    print(f"-> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
