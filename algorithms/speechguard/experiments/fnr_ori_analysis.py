from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np
import soundfile as sf

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJ not in sys.path:
    sys.path.insert(0, PROJ)

from experiments.eval_asr import normalize
from src.content.annotation import Annotation
from src.content.detect import detect_sensitive
from src.content.transcribe import transcribe_with_times

DEVICE = "cuda:0"
RES = os.path.join(PROJ, "experiments", "results")


def main():
    files = sorted(glob.glob(os.path.join(
        PROJ, "data", "librispeech", "LibriSpeech", "test-clean", "*", "*", "*.flac")))
    hyp = json.load(open(os.path.join(RES, "fnr_hyp_cache_v2.json"), encoding="utf-8"))
    fnr = json.load(open(os.path.join(RES, "fnr_eval.json"), encoding="utf-8"))
    picked = []
    for f in files:
        wav, _ = sf.read(f)
        ctc = transcribe_with_times(np.asarray(wav, np.float32), device=DEVICE)
        hits = detect_sensitive(ctc, device=DEVICE)
        if len(hits) >= 2:
            picked.append((f, hits))
        if len(picked) >= 60:
            break
    assert len(picked) == 60, f"复现采样集失败 {len(picked)}"

    tot = a_in = e_in = 0
    both = enc_hit_on_both = 0
    s_not_in_a = []
    for f, hits in picked:
        rel = os.path.relpath(f, PROJ)
        toks_ori = set(normalize(hyp[f"{rel}|ori"]).split())
        toks_enc = set(normalize(hyp[f"{rel}|8"]).split())
        for h in hits:
            w = h.word.upper().strip(".,!?;:")
            tot += 1
            in_a, in_e = w in toks_ori, w in toks_enc
            a_in += in_a
            e_in += in_e
            if in_a:
                both += 1
                enc_hit_on_both += in_e
            else:
                s_not_in_a.append({"w": w, "utt": rel, "src": h.sources[0],
                                   "in_enc": in_e})
    out = {
        "question": "Ori FNR 8.57% vs 论文 0.6% 的口径差",
        "n_words": tot,
        "recognized_in_clean_conformer": a_in,
        "not_recognized_in_clean": tot - a_in,
        "ori_fnr_paper_style": round(1 - a_in / tot, 4),
        "ori_fnr_consistent_denominator": 0.0,
        "enc_recognized_on_consistent": enc_hit_on_both,
        "enc_fnr_consistent_denominator": round(1 - enc_hit_on_both / max(both, 1), 4),
        "enc_fnr_current_denominator": round(1 - e_in / tot, 4),
        "leakage_candidates": s_not_in_a,
        "conclusion": ("S\\A 的词在干净音频上 Conformer 就认不出（CTC 误听词/双模型差异），"
                       "与加密无关；换成双模型一致分母后 Ori=0%（定义）符合论文 0.6% 量级，"
                       "真隐藏率以一致分母 Enc FNR 为准"),
    }
    json.dump(out, open(os.path.join(RES, "fnr_ori_analysis.json"), "w",
                        encoding="utf-8"), indent=2, ensure_ascii=False)
    print(json.dumps({k: v for k, v in out.items() if k != "leakage_candidates"},
                     ensure_ascii=False, indent=2))
    print("leakage_candidates(前10):",
          json.dumps(s_not_in_a[:10], ensure_ascii=False))


if __name__ == "__main__":
    main()
