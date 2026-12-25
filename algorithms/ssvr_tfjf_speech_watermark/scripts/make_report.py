"""Generate the reproduction report (``docs/复现报告.md``) from the result CSVs.

The paper's published numbers are hard-coded here so that the report always
shows a *side-by-side* comparison instead of a bare dump of our results.

Usage
    python scripts/make_report.py --results results --out docs/复现报告.md
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Optional

# ---------------------------------------------------------------------------
# Published reference values (Circuits Syst Signal Process 45:1374-1401, 2026)
# ---------------------------------------------------------------------------
PAPER_SNR = {  # Table 1 : j -> [d0.1, d0.2, d0.3, d0.4, d0.5, TFJF-SSVR]
    1:   [33.4759, 27.8315, 24.2604, 21.5790, 19.3678, 25.6061],
    2:   [31.3374, 26.9462, 23.7428, 21.2101, 19.0700, 24.9601],
    4:   [27.4573, 24.4818, 23.9329, 19.7443, 17.8082, 23.1775],
    8:   [27.6214, 23.4296, 20.2553, 17.7098, 15.5501, 22.3674],
    20:  [21.4708, 19.2613, 17.1575, 15.2037, 13.3894, 18.6584],
    40:  [21.6165, 19.1936, 16.9400, 14.8962, 13.0284, 18.5542],
    80:  [22.2370, 19.6286, 17.2393, 15.1035, 13.1739, 18.9314],
    160: [19.6024, 17.8772, 16.1342, 14.4181, 12.7537, 17.3061],
}

PAPER_PESQ = {  # Table 2
    1:   [4.452, 4.415, 4.369, 4.323, 4.269, 4.365],
    2:   [4.359, 4.271, 4.156, 4.020, 3.863, 4.151],
    4:   [3.868, 3.620, 3.380, 3.145, 2.923, 3.400],
    8:   [3.829, 3.513, 3.208, 2.958, 2.739, 3.284],
    20:  [3.487, 3.237, 2.983, 2.764, 2.572, 3.101],
    40:  [3.403, 3.086, 2.840, 2.619, 2.403, 2.965],
    80:  [3.487, 3.186, 2.924, 2.696, 2.475, 3.049],
    160: [3.472, 3.336, 3.181, 3.014, 2.844, 3.252],
}

PAPER_SSVR = {  # Table 4 : j -> (mean, std, cv)
    1: (1.0065, 0.0655, 0.0650),
    2: (1.0071, 0.1055, 0.1048),
    4: (1.0184, 0.1872, 0.1838),
    8: (1.0127, 0.1594, 0.1574),
    20: (1.0209, 0.2224, 0.2178),
    40: (1.0253, 0.2402, 0.2343),
    80: (1.0464, 0.3298, 0.3151),
    160: (1.1166, 0.5506, 0.4931),
}

# Table 6 / 7 / 11 : attack -> {j: [ssvr0.2, ssvr0.3, ssvr0.4, tfjf]}
PAPER_BER_COMMON = {
    "RS":   {1: [0, 0, 0, 0], 8: [0, 0, 0, 0], 40: [0, 0, 0, 0], 160: [0, 0, 0, 0]},
    "RQ":   {1: [3.60, 3.02, 2.76, 2.76], 8: [4.98, 4.00, 3.26, 3.26],
             40: [6.14, 4.86, 4.04, 4.06], 160: [7.92, 6.36, 5.64, 5.72]},
    "EA":   {1: [0.34, 0.36, 0.38, 0.16], 8: [0.56, 0.38, 0.30, 0.18],
             40: [0.80, 0.54, 0.46, 0.24], 160: [0.56, 0.50, 0.50, 0.26]},
    "LF4":  {1: [46.94, 44.88, 43.32, 44.68], 8: [0.04, 0, 0, 0],
             40: [0, 0, 0, 0], 160: [0, 0, 0, 0]},
    "LF6":  {1: [44.86, 42.38, 39.90, 41.34], 8: [0, 0, 0, 0],
             40: [0, 0, 0, 0], 160: [0, 0, 0, 0]},
    "N30":  {1: [0.10, 0.04, 0, 0.02], 8: [1.00, 0.52, 0.40, 0.40],
             40: [4.86, 2.88, 1.92, 1.90], 160: [2.64, 1.52, 1.02, 1.02]},
    "N20":  {1: [1.30, 0.86, 0.60, 0.62], 8: [7.12, 5.06, 3.82, 3.86],
             40: [13.56, 10.98, 9.20, 9.20], 160: [12.46, 10.18, 8.52, 8.52]},
    "N10":  {1: [8.54, 7.18, 6.64, 6.76], 8: [19.70, 16.82, 15.24, 16.14],
             40: [24.74, 21.72, 19.80, 21.00], 160: [24.18, 21.66, 20.18, 21.12]},
    "AS0.8":  {1: [0, 0, 0, 0], 8: [0, 0, 0, 0], 40: [0, 0, 0, 0], 160: [0, 0, 0, 0]},
    "AS0.9":  {1: [0, 0, 0, 0], 8: [0, 0, 0, 0], 40: [0, 0, 0, 0], 160: [0, 0, 0, 0]},
    "AS1.1":  {1: [0, 0, 0, 0], 8: [0, 0, 0, 0], 40: [0, 0, 0, 0], 160: [0, 0, 0, 0]},
    "AS1.2":  {1: [0, 0, 0, 0], 8: [0, 0, 0, 0], 40: [0, 0, 0, 0], 160: [0, 0, 0, 0]},
    "MP3128": {1: [1.44, 1.20, 1.10, 1.02], 8: [0, 0, 0, 0],
               40: [0, 0, 0, 0], 160: [0, 0, 0, 0]},
    "MP364":  {1: [1.72, 1.26, 1.14, 1.04], 8: [0, 0, 0, 0],
               40: [0, 0, 0, 0], 160: [0, 0, 0, 0]},
}

PAPER_BER_DESYNC = {
    "J1/10": {40: [2.32, 1.20, 0.62, 1.66], 160: [2.82, 1.66, 0.90, 2.34]},
    "J2/10": {40: [3.26, 1.80, 1.28, 2.60], 160: [3.58, 2.20, 1.20, 2.80]},
    "TS0.8": {40: [47.44, 46.20, 47.30, 47.04], 160: [21.06, 17.18, 15.26, 16.74]},
    "TS0.9": {40: [42.76, 42.86, 43.94, 43.12], 160: [16.92, 12.86, 11.02, 12.58]},
    "TS1.1": {40: [40.24, 40.02, 39.34, 40.00], 160: [12.90, 8.60, 6.80, 8.94]},
    "TS1.2": {40: [39.48, 37.74, 37.46, 38.72], 160: [14.16, 9.22, 6.88, 8.96]},
    "PS0.8": {40: [48.12, 48.44, 48.04, 47.80], 160: [22.44, 18.10, 15.96, 18.78]},
    "PS0.9": {40: [44.30, 42.38, 42.52, 43.12], 160: [17.14, 13.96, 11.26, 13.06]},
    "PS1.1": {40: [39.86, 40.38, 40.64, 40.22], 160: [13.02, 9.24, 6.70, 8.92]},
    "PS1.2": {40: [39.50, 38.50, 36.88, 37.70], 160: [14.12, 6.06, 6.92, 9.22]},
}

J_LABEL = {1: "1", 2: "2", 4: "4", 8: "8", 20: "lf/16", 40: "lf/8", 80: "lf/4", 160: "lf/2"}


# ---------------------------------------------------------------------------
def read_csv(path: Path) -> List[Dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def f(v, nd=2):
    try:
        return f"{float(v):.{nd}f}"
    except (TypeError, ValueError):
        return "—"


def md_table(header: List[str], rows: List[List[str]]) -> str:
    out = ["| " + " | ".join(header) + " |",
           "| " + " | ".join(["---"] * len(header)) + " |"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def build(results: Path) -> str:
    parts: List[str] = []
    grid = read_csv(results / "snr_pesq_grid.csv")
    common = read_csv(results / "ber_common_attacks.csv")
    desync = read_csv(results / "ber_desync_attacks.csv")
    case = read_csv(results / "case_study.csv")
    meta_path = results / "run_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    # ---- header ---------------------------------------------------------
    parts.append(
        "# 复现报告：SSVR + TFJF 语音合法性认证水印\n\n"
        "> 论文：F. Xu, J. Li, X. Xu, *A Robust Watermarking Method for Speech "
        "Legitimacy Authentication Based on SSVR and TFJF*, Circuits, Systems, "
        "and Signal Processing, 45:1374–1401 (2026), doi:10.1007/s00034-025-03292-6\n\n"
        f"> 数据：THCHS-30 子集（{meta.get('num_utts', '—')} 条 10 s / 16 kHz 单声道语音）\n\n"
        "> 本报告中的「本项目」列全部由 `scripts/run_experiments.py` 与 "
        "`scripts/run_case_study.py` 自动生成，论文列为原文表格数值。\n"
    )

    # ---- 1. summary -----------------------------------------------------
    parts.append("\n## 1. 复现结论速览\n")
    summary = []
    if grid:
        tfjf_rows = [r for r in grid if r["method"] == "TFJF-SSVR" and r["j"] == "8"]
        if tfjf_rows:
            r = tfjf_rows[0]
            summary.append(["无攻击 SNR @ j=8 (d 自适应)", f(PAPER_SNR[8][5]), f(r["snr_db"]),
                            f"{float(r['snr_db']) - PAPER_SNR[8][5]:+.2f} dB"])
            summary.append(["无攻击 PESQ @ j=8", f(PAPER_PESQ[8][5]), f(r["pesq"], 3),
                            f"{float(r['pesq'] or 0) - PAPER_PESQ[8][5]:+.3f}"])
    if common:
        for atk in ("RS", "MP364", "N10"):
            sel = [r for r in common if r["attack"] == atk and r["j"] == "160"
                   and r["method"] == "TFJF-SSVR"]
            if sel:
                p = PAPER_BER_COMMON.get(atk, {}).get(160, [None] * 4)[3]
                summary.append([f"BER({atk}) @ j=lf/2, TFJF", f(p), f(sel[0]["ber_percent"]),
                                f"{float(sel[0]['ber_percent']) - float(p):+.2f} pp"])
    if summary:
        parts.append(md_table(["指标", "论文", "本项目", "差异"], summary))

    # ---- 2. Table 1 / 2 -------------------------------------------------
    if grid:
        parts.append("\n\n## 2. 感知质量：论文 Table 1（SNR）与 Table 2（PESQ）\n")
        parts.append("每个单元格为「论文 / 本项目」。`TFJF` 列为 TFJF 自适应深度（论文 TFJF-SSVR）。\n")
        rows = []
        for j in [1, 2, 4, 8, 20, 40, 80, 160]:
            for d in ["0.1", "0.2", "0.3", "0.4", "0.5", "TFJF-adaptive"]:
                sel = [r for r in grid if int(r["j"]) == j and str(r["d"]) == d]
                if not sel:
                    continue
                r = sel[0]
                DEPTHS = ["0.1", "0.2", "0.3", "0.4", "0.5"]
                di = DEPTHS.index(d) if d in DEPTHS else 5
                rows.append([
                    J_LABEL[j], d,
                    f(PAPER_SNR[j][di]), f(r["snr_db"]),
                    f(PAPER_PESQ[j][di]), f(r["pesq"], 3),
                ])
        parts.append(md_table(
            ["j", "d", "SNR 论文", "SNR 本项目", "PESQ 论文", "PESQ 本项目"], rows))

    # ---- 3. Table 4 -----------------------------------------------------
    ssvr_csv = results / "ssvr_stats.csv"
    if ssvr_csv.exists():
        parts.append("\n\n## 3. 特征统计：论文 Table 4（SSVR 均值 / 标准差 / 变异系数）\n")
        rows = []
        for r in read_csv(ssvr_csv):
            j = int(r["j"])
            p = PAPER_SSVR.get(j)
            rows.append([J_LABEL.get(j, j), f(p[0], 4) if p else "—", f(r["mean"], 4),
                         f(p[1], 4) if p else "—", f(r["std"], 4),
                         f(p[2], 4) if p else "—", f(r["cv"], 4)])
        parts.append(md_table(
            ["j", "均值 论文", "均值 本项目", "标准差 论文", "标准差 本项目",
             "变异系数 论文", "变异系数 本项目"], rows))

    # ---- 4. robustness --------------------------------------------------
    if common:
        parts.append("\n\n## 4. 常用攻击（CPO）鲁棒性：论文 Table 6 / 7\n")
        parts.append("单元格为「论文 TFJF-SSVR / 本项目 TFJF-SSVR」。\n")
        rows = []
        for atk, per_j in PAPER_BER_COMMON.items():
            row = [atk]
            for j in (1, 8, 40, 160):
                sel = [r for r in common if r["attack"] == atk and int(r["j"]) == j
                       and r["method"] == "TFJF-SSVR"]
                ours = f(sel[0]["ber_percent"]) if sel else "—"
                row.append(f"{f(per_j.get(j, [0]*4)[3])} / {ours}")
            rows.append(row)
        parts.append(md_table(
            ["攻击", "j=1", "j=8", "j=lf/8", "j=lf/2"], rows))

    if desync:
        parts.append("\n\n## 5. 去同步攻击鲁棒性：论文 Table 11\n")
        rows = []
        for atk, per_j in PAPER_BER_DESYNC.items():
            row = [atk]
            for j in (40, 160):
                sel = [r for r in desync if r["attack"] == atk and int(r["j"]) == j
                       and r["method"] == "TFJF-SSVR"]
                ours = f(sel[0]["ber_percent"]) if sel else "—"
                row.append(f"{f(per_j.get(j, [0]*4)[3])} / {ours}")
            rows.append(row)
        parts.append(md_table(["攻击", "j=lf/8", "j=lf/2"], rows))

    # ---- 6. case study --------------------------------------------------
    if case:
        parts.append("\n\n## 6. 真实场景失效案例（我们新增的实验，对应加分项）\n")
        rows = []
        for r in case:
            rows.append([r["scenario"], f(r["ber_threshold_percent"]),
                         f(r.get("ber_learned_percent", "")),
                         f(r["snr_db"]), f(r["pesq"], 3)])
        parts.append(md_table(
            ["真实场景", "BER 阈值判决 (%)", "BER 可训练判决层 (%)", "SNR (dB)", "PESQ"], rows))

    return "\n".join(parts) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="docs/复现报告.md")
    args = ap.parse_args()
    text = build(Path(args.results))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"[report] -> {out} ({len(text)} chars)")


if __name__ == "__main__":
    main()
