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

from experiments.eval_asr import corpus_wer, load_asr, normalize
from experiments.eval_asv import dataset_eer, embed_wavs, eer_from_scores, load_asv
from src.acoustic.warping import protect, recover
from experiments.exp3_main_table import _attack_single

RES = os.path.join(PROJ, "experiments", "results")
CACHE = os.path.join(RES, "exp3_vctk_full_cache.json")
N_PER_SPK = 75
WER_N = 200


def eer_from_embs(embs, spk, max_imp=1000, seed=0):
    rng = np.random.default_rng(seed)
    gen, imp = [], []
    for i in range(len(embs)):
        same = np.where(spk == spk[i])[0]
        same = same[same != i]
        diff = np.where(spk != spk[i])[0]
        if len(same):
            gen.extend(embs[i] @ embs[same].T)
        if len(diff):
            pick = rng.choice(diff, size=min(len(diff), max_imp), replace=False)
            imp.extend(embs[i] @ embs[pick].T)
    return float(eer_from_scores(np.array(gen), np.array(imp)))


def load_speaker_set():
    out = []
    for d in sorted(glob.glob(os.path.join(
            PROJ, "data", "vctk", "wav48_silence_trimmed", "p*"))):
        spk = os.path.basename(d)
        if spk in ("s5", "log.txt") or not os.path.isdir(os.path.join(
                PROJ, "data", "vctk", "txt", spk)):
            continue
        fs = sorted(glob.glob(os.path.join(d, "*_mic1.flac")))[:N_PER_SPK]
        if fs:
            out.append((spk, fs))
    return out


def vctk_ref(flac):
    base = os.path.basename(flac).split("_mic")[0]
    tp = os.path.join(PROJ, "data", "vctk", "txt", base.split("_")[0], base + ".txt")
    return normalize(open(tp, encoding="utf-8", errors="replace").readline().strip())


def main():
    import torch
    import torchaudio
    speakers = load_speaker_set()
    total = sum(len(fs) for _, fs in speakers)
    print(f"VCTK 全集：{len(speakers)} 人 / {total} 句（论文 109/8163）", flush=True)
    sel = set(np.random.default_rng(7).choice(total, min(WER_N, total),
                                              replace=False).tolist())
    asv = load_asv("cuda:0")
    asr = load_asr(device="cuda:0", overrides="test_beam_size: 4")

    def load_resample(path):
        w, sr = sf.read(path)
        wt = torch.tensor(w, dtype=torch.float32).unsqueeze(0)
        if sr != 16000:
            wt = torchaudio.functional.resample(wt, sr, 16000)
        return wt.squeeze().numpy().astype(np.float64)

    embs = {s: [] for s in ("ori", "pro", "att", "rec")}
    spk_arr, wsub = [], {s: [] for s in ("ori", "pro", "att", "rec")}
    rsub = []
    rng_att = np.random.default_rng(2026)
    t0 = time.time()
    gi = 0
    for spk, fs in speakers:
        wavs = [load_resample(f) for f in fs]
        pairs = [protect(w, n=None, dist_range=(0.5, 0.6),
                         rng=np.random.default_rng(3000 + gi + j), mode="single")
                 for j, w in enumerate(wavs)]
        states = {
            "ori": wavs,
            "pro": [p for p, _ in pairs],
            "att": [_attack_single(np.asarray(p, np.float64), rng_att)
                    for p, _ in pairs],
            "rec": [recover(p, a, mode="single") for p, a in pairs],
        }
        for j, f in enumerate(fs):
            if gi + j in sel:
                rsub.append(vctk_ref(f))
                for s, xs in states.items():
                    wsub[s].append(np.asarray(xs[j], np.float32))
        for s, xs in states.items():
            embs[s].append(embed_wavs(asv, [np.asarray(x, np.float64) for x in xs]))
        if gi % (75 * 20) == 0 and gi:
            print(f"  {gi}/{total} ({time.time()-t0:.0f}s)", flush=True)
        spk_arr += [spk] * len(fs)
        gi += len(fs)
        del wavs, pairs, states

    def _obj(lst):
        a = np.empty(len(lst), dtype=object)
        for i, x in enumerate(lst):
            a[i] = x
        return a
    np.savez_compressed(os.path.join(RES, "vctk_full_wer_cache.npz"),
                        rsub=_obj(rsub),
                        **{f"w_{s}": _obj(wsub[s]) for s in wsub})

    out_states = {}
    for s in ("ori", "pro", "att", "rec"):
        E = np.concatenate(embs[s])
        out_states[s] = {"eer": round(eer_from_embs(E, np.array(spk_arr)), 4)}
        del E, embs[s]
        torch.cuda.empty_cache()
        print(f"  [{s}] EER={out_states[s]['eer']*100:.2f}% "
              f"({time.time()-t0:.0f}s)", flush=True)

    def _dump():
        m = dict(out_states)
        m["_meta"] = {"n_spk": len(speakers), "n_utts": total,
                      "protocol": "single/dist(0.5,0.6)/n~U[1,10]/ECAPA 1000imp/"
                                  f"Conformer beam4 WER_{WER_N}",
                      "paper_table4": "109 spk / 8163 utts / 44.0h"}
        json.dump(m, open(CACHE, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    _dump()

    for s in ("ori", "pro", "att", "rec"):
        wer, _, _ = corpus_wer(asr, wsub[s], rsub)
        out_states[s]["wer"] = round(float(wer), 4)
        out_states[s]["n_wer"] = len(wsub[s])
        del wsub[s]
        torch.cuda.empty_cache()
        print(f"  [{s}] WER={out_states[s]['wer']*100:.2f}% "
              f"({time.time()-t0:.0f}s)", flush=True)

    out_states["_meta"] = {"n_spk": len(speakers), "n_utts": total,
                           "protocol": "single/dist(0.5,0.6)/n~U[1,10]/ECAPA 1000imp/"
                                       f"Conformer beam4 WER_{WER_N}",
                           "paper_table4": "109 spk / 8163 utts / 44.0h"}
    json.dump(out_states, open(CACHE, "w", encoding="utf-8"), indent=2,
              ensure_ascii=False)
    print("saved ->", CACHE)


if __name__ == "__main__":
    main()
