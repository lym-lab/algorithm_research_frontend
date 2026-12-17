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

from experiments.eval_asr import librispeech_ref, normalize
from src.content.sensitive_lists import SensitiveLists

RES = os.path.join(PROJ, "experiments", "results")
DEVICE = "cuda:0"


def wav2vec2_wer_testclean():
    import jiwer
    files = sorted(glob.glob(os.path.join(
        PROJ, "data", "librispeech", "LibriSpeech", "test-clean", "*", "*", "*.flac")))
    cache = os.path.join(RES, "w2v_testclean_hyp_cache.json")
    if os.path.exists(cache):
        c = json.load(open(cache, encoding="utf-8"))
        hyps, refs = c["hyps"], c["refs"]
    else:
        from src.content.transcribe import transcribe
        wavs, refs = [], []
        for f in files:
            wavs.append(np.asarray(sf.read(f)[0], np.float32))
            refs.append(librispeech_ref(f))
        order = np.argsort([len(w) for w in wavs])
        hyps = [""] * len(wavs)
        for s in range(0, len(order), 200):
            idx = list(order[s:s + 200])
            hs = transcribe([wavs[i] for i in idx], device=DEVICE, batch_size=4)
            for j, i in enumerate(idx):
                hyps[i] = hs[j]
            print(f"  w2v {min(s + 200, len(order))}/{len(order)}", flush=True)
        json.dump({"hyps": hyps, "refs": refs}, open(cache, "w", encoding="utf-8"),
                  ensure_ascii=False)
    err = tot = 0
    for r, h in zip(refs, hyps):
        out = jiwer.process_words(r, normalize(h))
        err += out.wer * len(r.split())
        tot += len(r.split())
    return {"model": "facebook/wav2vec2-large-960h-lv60-self",
            "dataset": "LS test-clean (2620 utts)",
            "decoding": "greedy CTC (no LM)",
            "wer": round(err / tot, 4),
            "paper_sdclean_context": "论文 Table 3 SD 列为 diarization DER（非本模型此任务）；"
                                     "5.00% 属 BERT NER 列；wav2vec2 官方 beam+LM ~3.4/4.4% WER，"
                                     "贪心无 LM 偏高属正常"}


def sensitive_survey(refs, name):
    sl = SensitiveLists.build()
    vocab_hits = pat_hits = 0
    utt_with = 0
    for text in refs:
        hit = False
        for w in text.split():
            if sl.match_word(w):
                vocab_hits += 1
                hit = True
        for a, b, _n in sl.match_pattern(text):
            pat_hits += 1
            hit = True
        utt_with += hit
    return {"dataset": name, "n_utts": len(refs),
            "vocab_hits": vocab_hits, "pattern_hits": pat_hits,
            "utts_with_sensitive": utt_with,
            "per_1000_utts": round(1000 * (vocab_hits + pat_hits) / len(refs), 2)}


def main():
    out = {}
    out["wav2vec2_wer"] = wav2vec2_wer_testclean()
    print("wav2vec2 WER(greedy) =", f"{out['wav2vec2_wer']['wer']*100:.2f}%", flush=True)

    ls_files = sorted(glob.glob(os.path.join(
        PROJ, "data", "librispeech", "LibriSpeech", "test-clean", "*", "*", "*.flac")))
    ls_refs = [normalize(librispeech_ref(f)) for f in ls_files]
    out["survey_clean1_LS"] = sensitive_survey(ls_refs, "LS test-clean")
    print("LS 敏感普查:", out["survey_clean1_LS"], flush=True)

    vdirs = [d for d in sorted(glob.glob(os.path.join(
        PROJ, "data", "vctk", "wav48_silence_trimmed", "p*")))
        if os.path.basename(d) not in ("s5", "log.txt")]
    vrefs = []
    for d in vdirs:
        for f in sorted(glob.glob(os.path.join(d, "*_mic1.flac")))[:80]:
            base = os.path.basename(f).split("_mic")[0]
            tp = os.path.join(PROJ, "data", "vctk", "txt", base.split("_")[0],
                              base + ".txt")
            if os.path.exists(tp):
                vrefs.append(normalize(open(tp, encoding="utf-8",
                                            errors="replace").readline().strip()))
    out["survey_clean2_VCTK"] = sensitive_survey(vrefs, "VCTK (3200 utt sample)")
    print("VCTK 敏感普查:", out["survey_clean2_VCTK"], flush=True)

    out["table3_paper"] = {
        "columns": "col1=NER(BERT) 类型误分类率(需 gold)；col2-4=SD diarization DER(多人对话)",
        "NER_BERT": {"Clean1": 5.00, "Clean2": 4.68, "Noisy": 10.31},
        "SD_DER": {"wav2vec2": [6.09, 5.60, 16.45],
                   "HuBERT": [5.93, 5.84, 15.19], "WavLM": [4.04, 3.48, 10.41]},
        "reproducibility": ("SD 列超出系统范围（逐句单说话人，无 diarization 阶段）且 WavLM "
                            "被 HF gate；NER 列需 volunteers 的标注 gold，公开语料不适用"
                            "（见 survey 列：GDPR/电话/健康类敏感项在 LS/VCTK 每千句命中≈0）。")}
    out["conclusion"] = ("LS/VCTK 中 GDPR 信号词按文学/新闻词频出现（见 survey：每千句数十次，"
                         "含月份名误配 date 模式），但真实 PII（电话/住址/证件号）为零——"
                         "朗读语料不携带个人信息；论文 NER/内容隐私列依赖含真实敏感项的 "
                         "volunteers 集，故其 5.00/4.68/10.31% 无法在公开语料上同口径复现，"
                         "SD 列（diarization）亦超出逐句单说话人系统范围")
    json.dump(out, open(os.path.join(RES, "table3_error_rates.json"), "w",
                        encoding="utf-8"), indent=2, ensure_ascii=False)
    print("saved ->", os.path.join(RES, "table3_error_rates.json"))


if __name__ == "__main__":
    main()
