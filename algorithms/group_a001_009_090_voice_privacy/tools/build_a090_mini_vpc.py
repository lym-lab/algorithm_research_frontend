"""构造 a090 的"最小 VPC 数据集"（只为验证 pipeline/评测代码，不是论文复现数据）。

论文 Table 2 用的是 VPC 的 LibriSpeech/VCTK 子集；这里用 4 条 LibriSpeech 音频
（2 个说话人 × 2 条）伪造出 config 需要的全部 kaldi 目录：
    libri_dev_{enrolls,trials_f,trials_m}
    libri_test_{enrolls,trials_f,trials_m}
    vctk_dev_{enrolls,trials_f_all,trials_m_all}
    vctk_test_{enrolls,trials_f_all,trials_m_all}

每个目录写：wav.scp / utt2spk / spk2utt / spk2gender / text
"""
from __future__ import annotations

import glob
import os
import shutil
from pathlib import Path

REPO = Path("/opt/e2e-repro/third_party/speaker-anonymization")
DATA = REPO / "data" / "vpc_data"
WAV = DATA / "_wavs"

LIBS = {
    "speaker_a": sorted(glob.glob("/opt/e2e-repro/data/src/LibriSpeech/test-clean/4446/**/*.flac", recursive=True))[:2],
    "speaker_b": sorted(glob.glob("/opt/e2e-repro/data/src/LibriSpeech/train-clean-100/103/**/*.flac", recursive=True))[:2],
}

SUBSETS = [
    "libri_dev_enrolls", "libri_dev_trials_f", "libri_dev_trials_m",
    "libri_test_enrolls", "libri_test_trials_f", "libri_test_trials_m",
    "vctk_dev_enrolls",
    "vctk_dev_trials_f_all", "vctk_dev_trials_f_common", "vctk_dev_trials_f",
    "vctk_dev_trials_m_all", "vctk_dev_trials_m_common", "vctk_dev_trials_m",
    "vctk_test_enrolls",
    "vctk_test_trials_f_all", "vctk_test_trials_f_common", "vctk_test_trials_f",
    "vctk_test_trials_m_all", "vctk_test_trials_m_common", "vctk_test_trials_m",
]


def transcript(path: str) -> str:
    chap = os.path.dirname(path)
    base = os.path.splitext(os.path.basename(path))[0]
    for tf in glob.glob(os.path.join(chap, "*.trans.txt")):
        for line in open(tf, encoding="utf-8"):
            p = line.strip().split(" ", 1)
            if len(p) == 2 and p[0] == base:
                return p[1]
    return "hello world"


def main() -> None:
    WAV.mkdir(parents=True, exist_ok=True)
    utts = []
    for spk, files in LIBS.items():
        for i, f in enumerate(files):
            dst = WAV / f"{spk}_{i}.wav"
            if not dst.exists():
                shutil.copy(f, dst)
            utts.append((f"{spk}_{i}", spk, dst, transcript(f)))
    for sub in SUBSETS:
        d = DATA / sub
        d.mkdir(parents=True, exist_ok=True)
        # enroll 用每个说话人 1 条，trials 用全部
        rows = utts if "enrolls" not in sub else [u for u in utts if u[0].endswith("_0")]
        with open(d / "wav.scp", "w") as f:
            for u, _s, p, _t in rows:
                f.write(f"{u} {p}\n")
        with open(d / "utt2spk", "w") as f:
            for u, s, _p, _t in rows:
                f.write(f"{u} {s}\n")
        with open(d / "spk2utt", "w") as f:
            for s in sorted({x[1] for x in rows}):
                f.write(f"{s} " + " ".join(x[0] for x in rows if x[1] == s) + "\n")
        with open(d / "spk2gender", "w") as f:
            for s in sorted({x[1] for x in rows}):
                f.write(f"{s} f\n")
        with open(d / "text", "w") as f:
            for u, _s, _p, t in rows:
                f.write(f"{u} {t}\n")
        # utt2dur（prepare_evaluation_data 会 copy 这个文件）
        import soundfile as sf

        with open(d / "utt2dur", "w") as f:
            for u, _s, p, _t in rows:
                info = sf.info(str(p))
                f.write(f"{u} {info.duration:.3f}\n")
        # 论文 VPC 格式要求的两个文件
        if "enrolls" in sub:
            with open(d / "enrolls", "w", encoding="utf-8") as f:
                for u, _s, _p, _t in rows:
                    f.write(f"{u}\n")
        else:
            # trials: <enroll_spk> <trial_utt> target|nontarget（asv.py 按 `== 'target'` 解析！）
            all_spks = sorted({x[1] for x in utts})
            with open(d / "trials", "w", encoding="utf-8") as f:
                for u, s, _p, _t in rows:
                    for enr_spk in all_spks:
                        label = "target" if enr_spk == s else "nontarget"
                        f.write(f"{enr_spk} {u} {label}\n")
        print("built", d)


if __name__ == "__main__":
    main()
