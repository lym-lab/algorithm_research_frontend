from __future__ import annotations

import glob
import json
import os
import sys
import time

import numpy as np
import soundfile as sf

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJ not in sys.path:
    sys.path.insert(0, PROJ)

from experiments.eval_asr import (
    librispeech_ref, load_asr, normalize, transcribe)
from src.content.annotation import Annotation
from src.content.detect import detect_sensitive
from src.content.encrypt import decrypt_spans, encrypt_spans, gen_key
from src.content.sensitive_lists import SensitiveLists
from src.content.transcribe import transcribe_with_times

SR = 16000
N_UTTS = 60
MARGINS = [4, 8, 12, 16]
DEVICE = "cuda:0"


def group_consecutive(idxs: list[int]) -> list[list[int]]:
    groups, cur = [], [idxs[0]]
    for i in idxs[1:]:
        if i == cur[-1] + 1:
            cur.append(i)
        else:
            groups.append(cur)
            cur = [i]
    groups.append(cur)
    return groups


def main():
    files = sorted(glob.glob(os.path.join(
        PROJ, "data", "librispeech", "LibriSpeech", "test-clean", "*", "*", "*.flac")))
    sl = SensitiveLists.build()

    print("扫描 test-clean 采样（CTC 转写 + 自动检测）...", flush=True)
    picked, t0 = [], time.time()
    scanned = 0
    for f in files:
        wav, _ = sf.read(f)
        wav = wav.astype(np.float32)
        ctc = transcribe_with_times(wav, device=DEVICE)
        hits = detect_sensitive(ctc, sl, device=DEVICE)
        scanned += 1
        if len(hits) >= 2:
            picked.append((f, wav, ctc, hits))
        if len(picked) >= N_UTTS:
            break
    print(f"采样 {len(picked)} 句（扫描 {scanned} 句）/ 用时 {time.time() - t0:.0f}s "
          f"，敏感词共 {sum(len(h) for *_, h in picked)} 个", flush=True)

    jobs = []
    metas = []
    for f, wav, ctc, hits in picked:
        ref = librispeech_ref(f)
        rel = os.path.relpath(f, PROJ)
        ann = Annotation.from_ctc(f, ctc)
        for g in group_consecutive(sorted(h.idx for h in hits)):
            by_idx = {h.idx: h for h in hits}
            ann.mark_words(g, by_idx[g[0]].sources[0])

        pcm = (np.clip(wav, -1, 1) * 32767).astype(np.int16)
        sensitive = {}
        for h in hits:
            sensitive[h.word.upper().strip(".,!?;:")] = {
                "w": h.word, "t0": round(h.t0, 3), "t1": round(h.t1, 3),
                "dur": round(h.t1 - h.t0, 3), "src": h.sources[0]}
        meta = {"file": os.path.relpath(f, PROJ), "ref": ref,
                "words": list(sensitive.values())}
        for m in MARGINS:
            spans = ann.merge_spans(margin_frames=m)
            keys = [gen_key() for _ in spans]
            enc = encrypt_spans(pcm, spans, keys)
            assert np.array_equal(decrypt_spans(enc, spans, keys), pcm), "解密还原失败"
            jobs.append((rel, m, enc.astype(np.float32) / 32768.0))
        jobs.append((rel, "ori", wav))
        meta["cov_frames"] = {str(m): sum(fe - fs + 1
                                         for fs, fe in ann.merge_spans(margin_frames=m))
                              for m in MARGINS}
        meta["total_frames"] = int(np.ceil(len(pcm) / 576))
        metas.append(meta)

    cache_path = os.path.join(PROJ, "experiments", "results", "fnr_hyp_cache_v2.json")
    cache = {}
    if os.path.exists(cache_path):
        cache = json.load(open(cache_path, encoding="utf-8"))
    todo = [(r, m, w) for r, m, w in jobs if f"{r}|{m}" not in cache]
    print(f"缓存命中 {len(jobs) - len(todo)}/{len(jobs)}", flush=True)
    if todo:
        print("加载 Conformer（test_beam_size=4，与 M3 WER 评估同配置）...", flush=True)
        model = load_asr(device=DEVICE, overrides="test_beam_size: 4")
        print(f"转写 {len(todo)} 条音频 ...", flush=True)
        t0 = time.time()
        hyps = []
        CH = 30
        for s in range(0, len(todo), CH):
            hyps += transcribe(model, [w for _, _, w in todo[s:s + CH]], batch_size=2)
            el = time.time() - t0
            print(f"  {len(hyps)}/{len(todo)}（{el:.0f}s，"
                  f"{el / len(hyps) * (len(todo) - len(hyps)):.0f}s 后完成）", flush=True)
        for (r, m, _), hyp in zip(todo, hyps):
            cache[f"{r}|{m}"] = hyp
        json.dump(cache, open(cache_path, "w", encoding="utf-8"), ensure_ascii=False)

    by_utt: dict[str, dict] = {}
    for r, m, _ in jobs:
        by_utt.setdefault(r, {})[m] = cache[f"{r}|{m}"]

    def score(key):
        total = rec = 0
        survivors = []
        for meta in metas:
            hyp_tokens = set(normalize(by_utt[meta["file"]][key]).split())
            for w in meta["words"]:
                total += 1
                if w["w"].upper().strip(".,!?;:") in hyp_tokens:
                    rec += 1
                    survivors.append({**w, "utt": meta["file"]})
        return total, rec, survivors

    results = {"protocol": {
        "dataset": "LibriSpeech test-clean", "n_utts": len(metas),
        "asr_eval": "speechbrain/asr-conformer-transformerlm-librispeech",
        "timestamps": "wav2vec2-large-960h-lv60-self CTC",
        "margins_frames": MARGINS,
        "fnr_def": "加密后 ASR 未识别出的敏感词比例（论文 Table 7 口径，越高越私密）"},
        "ori": {}, "enc": {}, "diagnostics": {}}

    st, rec, _ = score("ori")
    results["ori"] = {"sensitive": st, "recognized": rec, "fnr": 1 - rec / st}
    print(f"Ori: 敏感词 {st}，ASR 识别 {rec}，FNR={1 - rec / st:.2%}（论文 ≈0.6%）")

    import jiwer
    for m in MARGINS:
        st, rec, surv = score(m)
        wers = [jiwer.wer(normalize(meta["ref"]), normalize(by_utt[meta["file"]][m]))
                for meta in metas]
        cov = np.mean([meta["cov_frames"][str(m)] / meta["total_frames"] for meta in metas])
        results["enc"][str(m)] = {
            "sensitive": st, "recognized": rec, "fnr": 1 - rec / st,
            "wer_overall": float(np.mean(wers)), "frame_coverage": float(cov)}
        results["diagnostics"][str(m)] = surv
        print(f"Enc margin={m:2d}帧: FNR={1 - rec / st:.2%}（论文 Enc≈95.88%）"
              f" 仍识别 {rec}/{st}  整句WER={np.mean(wers):.2%}"
              f"  加密帧占比={cov:.1%}", flush=True)

    out = os.path.join(PROJ, "experiments", "results", "fnr_eval.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)
    print("saved ->", out)

    surv = results["diagnostics"][str(MARGINS[-1])]
    if surv:
        from collections import Counter
        print(f"\n[诊断] margin={MARGINS[-1]} 仍被识别的词（共 {len(surv)}）:")
        for src, cnt in Counter(s["src"] for s in surv).most_common():
            print(f"  {src}: {cnt}")
        for s in sorted(surv, key=lambda x: x["dur"]):
            print(f"  {s['w']:14s} dur={s['dur']:.2f}s src={s['src']:16s} utt=..{s['utt'][-20:]}")


if __name__ == "__main__":
    main()
