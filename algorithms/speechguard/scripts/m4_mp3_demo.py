import glob
import os
import sys

import numpy as np
import soundfile as sf

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ)

from experiments.eval_asr import librispeech_ref
from src.content.annotation import Annotation
from src.content.detect import detect_sensitive
from src.content.mp3_crypto import (
    encode_mp3, parse, quiet_mp3, encrypt_mp3, decrypt_mp3,
    time_spans_to_frames)
from src.content.transcribe import transcribe_with_times
from src.content.encrypt import gen_key

SR = 16000


def main():
    files = sorted(glob.glob(os.path.join(
        PROJ, "data/librispeech/LibriSpeech/dev-clean/*/*/*.flac")))
    wav = ctc = hits = path = None
    for f in files:
        w, _ = sf.read(f)
        w = w.astype(np.float32)
        c = transcribe_with_times(w, device="cuda:0")
        h = detect_sensitive(c)
        if len(h) >= 2 and any(s.startswith("ner:") for hi in h for s in hi.sources):
            wav, ctc, hits, path = w, c, h, f
            break
    assert wav is not None, "no suitable utterance"
    print(f"utt: {os.path.basename(path)}  ref: {librispeech_ref(path)}")
    print(f"敏感项: {[(h.word, h.sources[0]) for h in hits]}")

    ann = Annotation.from_ctc(path, ctc)
    groups, cur = [], [hits[0].idx]
    for h in hits[1:]:
        if h.idx == cur[-1] + 1:
            cur.append(h.idx)
        else:
            groups.append(cur)
            cur = [h.idx]
    groups.append(cur)
    by_idx = {h.idx: h for h in hits}
    for g in groups:
        ann.mark_words(g, by_idx[g[0]].sources[0])

    outdir = os.path.join(PROJ, "assets")
    tmp_wav = os.path.join(outdir, "_demo16k.wav")
    sf.write(tmp_wav, wav, SR)
    orig = os.path.join(outdir, "mp3_demo_original.mp3")
    encode_mp3(tmp_wav, orig)
    os.remove(tmp_wav)
    data = open(orig, "rb").read()
    doc = parse(data)

    spans_sec = [(fs * 576 / SR, (fe + 1) * 576 / SR)
                 for fs, fe in ann.merge_spans(margin_frames=8)]
    ranges = time_spans_to_frames(doc, spans_sec)
    keys = [gen_key() for _ in ranges]
    enc = encrypt_mp3(data, ranges, keys)
    open(os.path.join(outdir, "mp3_demo_encrypted.mp3"), "wb").write(enc)
    open(os.path.join(outdir, "mp3_demo_quiet.mp3"), "wb").write(quiet_mp3(data, ranges))
    assert decrypt_mp3(enc, ranges, keys) == data, "MP3 解密还原失败"
    print(f"加密对象: {len(ranges)} 组 / MP3 帧 {ranges}")
    print("已生成: assets/mp3_demo_{original,encrypted,quiet}.mp3")


if __name__ == "__main__":
    main()
