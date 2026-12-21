"""MUSDB18 → 10 秒三件套切片管线(论文 §5.2:44.1kHz,10s 片段)。

兼容两种布局:
- musdb18(HQ)目录式:每曲文件夹内 mixture.wav / vocals.wav / accompaniment.wav;
- musdb18(压缩版)stem 式:每曲一个 <track>.mp4,含 5 stem
  [mixture, drums, bass, other, vocals](stempeg+ffmpeg 解码),accompaniment=drums+bass+other。
输出:experiments/<name>/clips/ 下每片段三个文件:
  {track}_{idx:03d}_mix.wav / _voc.wav / _acc.wav
用法:python tools/clip_dataset.py --musdb data/musdb18 --out experiments/baseline/clips \
      --clip-sec 10 --max-per-track 2 --sr 44100 [--limit-tracks N]
"""
import argparse
from pathlib import Path

import numpy as np
import soundfile as sf


def load_stems(tr: Path, sr: int):
    """返回 (mix, voc, acc) 单声道 float32 (samples,),自动适配两种布局。

    tr 可为:HQ 布局的曲目目录 / 压缩版布局的 <track>.stem.mp4 文件。
    """
    import torch
    import torchaudio.functional as AF

    def to_mono_resample(wav, in_sr):
        t = torch.from_numpy(np.asarray(wav, dtype=np.float32))
        if t.dim() == 2:                     # (samples, ch)
            t = t.mean(dim=1)
        if in_sr != sr:
            t = AF.resample(t, in_sr, sr)
        return t

    if tr.is_dir() and (tr / "mixture.wav").exists():          # HQ 布局
        out = []
        for name in ("mixture", "vocals", "accompaniment"):
            w, s = sf.read(tr / f"{name}.wav", dtype="float32", always_2d=True)
            out.append(to_mono_resample(w.T.mean(axis=0), s))
        return tuple(out)

    mp4 = tr if tr.suffix == ".mp4" else None
    if mp4 is None:
        mp4s = list(tr.glob("*.mp4"))
        mp4 = mp4s[0] if mp4s else None
    if mp4 is not None:                                        # 压缩 stem 布局
        import stempeg
        stems, s = stempeg.read_stems(str(mp4))
        mix = to_mono_resample(stems[0], s)
        voc = to_mono_resample(stems[4], s)
        acc = to_mono_resample(stems[1] + stems[2] + stems[3], s)
        return mix, voc, acc
    raise FileNotFoundError(f"{tr} 下既无 wav 也无 mp4 stem")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--musdb", required=True, help="musdb18 根目录(含 train/test)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--clip-sec", type=float, default=10.0)
    ap.add_argument("--max-per-track", type=int, default=2, help="每曲最多取几个片段")
    ap.add_argument("--limit-tracks", type=int, default=0, help="总共最多处理几曲(0=不限)")
    ap.add_argument("--sr", type=int, default=44100)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import numpy as np
    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    roots = [Path(args.musdb) / s for s in ("train", "test")]
    tracks = []
    for r in roots:
        if not r.exists():
            continue
        tracks += sorted(r.glob("*.mp4"))                                # stem:每 mp4 一曲
        tracks += sorted(p for p in r.iterdir()
                         if p.is_dir() and (p / "mixture.wav").exists())  # HQ 布局
    tracks = sorted(set(tracks))
    if args.limit_tracks:
        tracks = tracks[: args.limit_tracks]
    n_clip = 0
    for tr in tracks:
        try:
            mix, voc, acc = load_stems(tr, args.sr)
        except Exception as e:
            print(f"[跳过] {tr.name}: {type(e).__name__} {e}")
            continue
        mix = mix.numpy()
        voc = voc.numpy()
        acc = acc.numpy()
        L = int(args.clip_sec * args.sr)
        n_ok = 0
        for start in range(0, len(mix) - L + 1, L):
            if n_ok >= args.max_per_track:
                break
            seg = slice(start, start + L)
            if np.abs(voc[seg]).max() < 1e-4:      # 跳过纯伴奏段(无人声)
                continue
            tag = f"{tr.name.replace(' ', '_')}_{n_ok:03d}"
            sf.write(out / f"{tag}_mix.wav", mix[seg], args.sr)
            sf.write(out / f"{tag}_voc.wav", voc[seg], args.sr)
            sf.write(out / f"{tag}_acc.wav", acc[seg], args.sr)
            n_ok += 1
            n_clip += 1
    print(f"完成:{len(tracks)} 曲 → {n_clip} 个片段 → {out}")


if __name__ == "__main__":
    main()
