from __future__ import annotations

import json
import os
import sys

import numpy as np
import soundfile as sf

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJ not in sys.path:
    sys.path.insert(0, PROJ)

from scripts.self_recorded_quality_eval import (
    REF, SR, _sentence_windows, evaluate)

SELF = os.path.join(PROJ, "data", "self_recorded")
OUT = os.path.join(SELF, "processed", "utterances")
MANIFEST = os.path.join(SELF, "processed", "volunteers_manifest.json")

GROUP = {"person8": "native", "person9": "native", "person10": "native",
         "person11": "native", "person6": "colloquial"}


def main():
    people = sorted(f[:-4] for f in os.listdir(os.path.join(SELF, "processed", "full16k"))
                    if f.endswith(".wav"))
    ref_text = {sid: t for _p, sid, t in REF}
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for p in people:
        r = evaluate(p, "cpu")
        wins = _sentence_windows(r["sentences"], r["_wav"], r["signal"]["noise_floor_db"])
        pdir = os.path.join(OUT, p)
        os.makedirs(pdir, exist_ok=True)
        n_cut = 0
        for part, sid, _t in REF:
            if sid not in wins:
                continue
            lo, hi = wins[sid]
            if hi - lo < 1.0:
                print(f"  跳过 {p}/{sid}（窗口 {hi - lo:.1f}s 过短）")
                continue
            wav = r["_wav"][max(int(lo * SR), 0):int(hi * SR)]
            if len(wav) < SR:
                print(f"  跳过 {p}/{sid}（有效音频 {len(wav) / SR:.1f}s 过短）")
                continue
            peak = float(np.abs(wav).max())
            if peak > 0.999:
                wav = wav / peak * 0.999
            sf.write(os.path.join(pdir, f"{sid}.wav"), wav, SR)
            rows.append({"utt": f"{p}_{sid}", "person": p, "sid": sid,
                         "part": part, "group": GROUP.get(p, "clear"),
                         "ref": ref_text[sid],
                         "t0": round(lo, 2), "t1": round(hi, 2),
                         "dur_s": round(len(wav) / SR, 2)})
            n_cut += 1
        print(f"{p}: {n_cut} 句 / {sum(x['dur_s'] for x in rows if x['person'] == p):.0f}s",
              flush=True)
    json.dump(rows, open(MANIFEST, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    acd = [x for x in rows if x["part"] in "ACD"]
    print(f"\nmanifest: {len(rows)} 条（A/C/D 主协议 {len(acd)} 条 / "
          f"{len({x['person'] for x in acd})} 人 / "
          f"{sum(x['dur_s'] for x in acd) / 60:.1f} min）-> {MANIFEST}")


if __name__ == "__main__":
    main()
