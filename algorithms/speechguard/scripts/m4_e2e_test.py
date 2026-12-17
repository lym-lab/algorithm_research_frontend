import glob
import os
import sys

import numpy as np
import soundfile as sf

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ)

from experiments.eval_asr import librispeech_ref, normalize
from src.content.align import align_words
from src.content.encrypt import decrypt_spans, encrypt_spans, gen_key
from src.content.ner import extract_entities
from src.content.sensitive_lists import SensitiveLists
from src.content.transcribe import transcribe

SR = 16000
FRAME_LEN = 576
MARGIN_FRAMES = 8


def main():
    files = sorted(glob.glob(os.path.join(
        PROJ, "data/librispeech/LibriSpeech/dev-clean/*/*/*.flac")))
    chosen = []
    for f in files:
        ref = librispeech_ref(f)
        ents = extract_entities(ref, device="cpu")
        if ents:
            chosen.append((f, ref, ents))
        if len(chosen) >= 6:
            break
    print(f"含实体语音 {len(chosen)} 条", flush=True)

    sl = SensitiveLists.build()
    fnr_hits, fnr_total = 0, 0
    for f, ref, ents in chosen:
        wav, sr = sf.read(f)
        wav = wav.astype(np.float64)
        word_times = {w: (t0, t1) for w, t0, t1 in align_words(wav, ref)}
        spans = []
        for ent, lab, s0, e0 in ents:
            for w in ent.split():
                if w in word_times:
                    t0, t1 = word_times[w]
                    fs = max(int(np.floor(t0 * SR / FRAME_LEN)) - MARGIN_FRAMES, 0)
                    fe = int(np.ceil(t1 * SR / FRAME_LEN)) + MARGIN_FRAMES
                    spans.append((fs, fe))
        spans.sort()
        merged = []
        for fs, fe in spans:
            if merged and fs <= merged[-1][1] + 1:
                merged[-1] = (merged[-1][0], max(merged[-1][1], fe))
            else:
                merged.append((fs, fe))
        spans = merged
        keys = [gen_key() for _ in spans]
        pcm = (np.clip(wav, -1, 1) * 32767).astype(np.int16)
        enc = encrypt_spans(pcm, spans, keys)
        dec = decrypt_spans(enc, spans, keys)
        assert np.array_equal(dec, pcm), "解密还原失败"
        hyp = transcribe([enc.astype(np.float64) / 32767.0])[0]
        for ent, lab, _, _ in ents:
            for w in ent.split():
                fnr_total += 1
                still = w in hyp.split()
                fnr_hits += still
        n_frames = int(np.ceil(len(pcm) / FRAME_LEN))
        cov = sum(fe - fs + 1 for fs, fe in spans) / n_frames
        print(f"  {os.path.basename(f)}: 实体 {[e[0] for e in ents]} "
              f"帧覆盖 {cov:.1%} 解密✓", flush=True)

    fnr_miss = 1.0 - fnr_hits / max(fnr_total, 1)
    print(f"\nEnc FNR（加密后敏感词 ASR 识别率）= {fnr_hits/max(fnr_total,1):.2%} "
          f"({fnr_hits}/{fnr_total}) → 论文口径 FNR(认不出)={fnr_miss:.2%}（论文 Enc 95.88%）")


if __name__ == "__main__":
    main()
