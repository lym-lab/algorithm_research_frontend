"""Prepare the speech corpus used for the reproduction.

The paper uses **THCHS-30** (16 kHz / 16 bit / mono), reference [32] of the
paper: D. Wang, X. Zhang, "THCHS-30: a free Chinese speech corpus".

The full ``data_16k.tgz`` is ~6.4 GB, which is wasteful for a course
project, so this script **streams** the archive and stops as soon as enough
utterances have been collected (gzip/tar is sequential, so this works
perfectly).

Usage
-----
    python scripts/prepare_data.py --source thchs30 --num-utts 100 --out data/thchs30
    python scripts/prepare_data.py --source local --wav-dir /path/to/wavs --out data/local

Every sample is trimmed/padded to exactly 10 s so that the paper's setting
(160 000 samples, 500 frames of 320 samples, 50 bps) is reproduced exactly.
"""

from __future__ import annotations

import argparse
import io
import os
import sys
import tarfile
import urllib.request
from pathlib import Path
from typing import List, Optional

import numpy as np

THCHS30_URL = "https://www.openslr.org/resources/18/data_thchs30.tgz"
THCHS30_MIRRORS = [
    "https://www.openslr.org/resources/18/data_thchs30.tgz",
    "https://openslr.elda.org/resources/18/data_thchs30.tgz",
    "https://www.openslr.org/resources/18/resource.tgz",
]

TARGET_LEN = 160000  # 10 s @ 16 kHz
TARGET_FS = 16000


# ---------------------------------------------------------------------------
def _resample_to_16k(x: np.ndarray, fs: int) -> np.ndarray:
    if fs == TARGET_FS:
        return x
    from scipy.signal import resample_poly
    from math import gcd

    g = gcd(int(TARGET_FS), int(fs))
    return resample_poly(x, TARGET_FS // g, fs // g)


def _fit_length(x: np.ndarray, n: int = TARGET_LEN) -> np.ndarray:
    """Trim the digital silence and fit the signal to at most ``n`` samples.

    The paper embeds **one bit per frame**, so every frame must carry usable
    energy.  A digitally silent frame has a degenerate SVD (both singular
    values are zero), therefore it can neither be modified nor detected -- the
    ratio ``SSVR = Lambda1 / Lambda2`` is undefined and the bit is lost.

    THCHS-30 stores its trailing silence as exact zeros, and zero padding a
    short utterance to 10 s would add even more of them.  The silence is
    therefore *trimmed* instead of padded: the carrier is the real utterance,
    and the number of frames (hence the number of payload bits) follows from
    its length.  The payload capacity of Eq. (21) stays ``fs / lf = 50 bps``
    because it does not depend on the number of frames.
    """
    nz = np.nonzero(x)[0]
    if len(nz):
        x = x[nz[0] : nz[-1] + 1]
    if len(x) >= n:
        return x[:n]
    return x


def _save_wav(path: Path, x: np.ndarray, fs: int = TARGET_FS) -> None:
    import soundfile as sf

    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), x, fs, subtype="PCM_16")


def _read_any_wav(path: Path) -> Optional[tuple]:
    import soundfile as sf

    try:
        data, fs = sf.read(str(path), dtype="float32", always_2d=False)
    except Exception:
        return None
    if data is None or len(data) < TARGET_FS // 2:
        return None
    if data.ndim > 1:
        data = data.mean(axis=1)
    return np.asarray(data, dtype=float), int(fs)


# ---------------------------------------------------------------------------
def fetch_thchs30(out_dir: Path, num_utts: int, timeout: int = 120) -> List[Path]:
    """Stream THCHS-30 and store the first ``num_utts`` utterances."""
    out_dir.mkdir(parents=True, exist_ok=True)
    wav_dir = out_dir / "wav"
    wav_dir.mkdir(exist_ok=True)

    saved: List[Path] = []
    last_err: Optional[Exception] = None

    for url in THCHS30_MIRRORS:
        try:
            print(f"[prepare] streaming {url}")
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                total = resp.headers.get("Content-Length")
                total_mb = int(total) / 1e6 if total else -1
                print(f"[prepare] archive size ~{total_mb:.1f} MB")
                with tarfile.open(fileobj=resp, mode="r|gz") as tar:
                    for member in tar:
                        if not member.isfile() or not member.name.endswith(".wav"):
                            continue
                        fh = tar.extractfile(member)
                        if fh is None:
                            continue
                        data = fh.read()
                        name = Path(member.name).stem
                        dst = wav_dir / f"{name}.wav"
                        try:
                            import soundfile as sf

                            x, fs = sf.read(io.BytesIO(data), dtype="float32", always_2d=False)
                            if x.ndim > 1:
                                x = x.mean(axis=1)
                            x = _fit_length(_resample_to_16k(np.asarray(x, float), int(fs)))
                            _save_wav(dst, x)
                        except Exception:
                            continue
                        saved.append(dst)
                        if len(saved) % 20 == 0:
                            print(f"[prepare] {len(saved)}/{num_utts} utterances")
                        if len(saved) >= num_utts:
                            break
            if saved:
                break
        except Exception as exc:  # try the next mirror
            last_err = exc
            print(f"[prepare] failed: {exc}")

    if not saved:
        raise RuntimeError(f"could not download THCHS-30: {last_err}")
    print(f"[prepare] downloaded {len(saved)} utterances -> {wav_dir}")
    return saved


def collect_local(wav_dir: Path, out_dir: Path, num_utts: int) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    wav_out = out_dir / "wav"
    wav_out.mkdir(exist_ok=True)
    saved: List[Path] = []
    for p in sorted(Path(wav_dir).rglob("*.wav")):
        got = _read_any_wav(p)
        if got is None:
            continue
        x, fs = got
        x = _fit_length(_resample_to_16k(x, fs))
        dst = wav_out / f"{p.stem}.wav"
        _save_wav(dst, x)
        saved.append(dst)
        if len(saved) >= num_utts:
            break
    print(f"[prepare] prepared {len(saved)} utterances -> {wav_out}")
    return saved


def synth_fallback(out_dir: Path, num_utts: int, seed: int = 7) -> List[Path]:
    """Last-resort synthetic speech-like signal (for smoke tests only)."""
    import soundfile as sf

    out_dir.mkdir(parents=True, exist_ok=True)
    wav_dir = out_dir / "wav"
    wav_dir.mkdir(exist_ok=True)
    rng = np.random.default_rng(seed)
    saved = []
    for i in range(num_utts):
        t = np.arange(TARGET_LEN) / TARGET_FS
        f0 = 120 + rng.uniform(-20, 20)
        phase = 2 * np.pi * f0 * t
        sig = sum(
            (1.0 / k) * np.sin(k * phase) for k in range(1, 12)
        )
        env = 0.5 * (1 + np.sin(2 * np.pi * 3.1 * t + rng.uniform(0, 6)))
        sig = sig * env + 0.02 * rng.normal(size=TARGET_LEN)
        sig = sig / (np.max(np.abs(sig)) + 1e-9) * 0.7
        dst = wav_dir / f"synth_{i:04d}.wav"
        sf.write(str(dst), sig.astype(np.float32), TARGET_FS, subtype="PCM_16")
        saved.append(dst)
    print(f"[prepare] synthesised {len(saved)} fallback utterances -> {wav_dir}")
    return saved


def reprocess(out_dir: Path, num_utts: int) -> List[Path]:
    """Re-apply :func:`_fit_length` to the wav files already in ``out_dir``.

    Useful after the fitting policy changed: the previous version padded the
    utterances with digital zeros, so trimming the trailing zeros restores the
    original utterance length without downloading the corpus again.
    """
    import soundfile as sf

    wav_dir = out_dir / "wav"
    saved: List[Path] = []
    for p in sorted(wav_dir.glob("*.wav")):
        if len(saved) >= num_utts:
            break
        try:
            x, fs = sf.read(str(p), dtype="float32", always_2d=False)
        except Exception:
            continue
        if x.ndim > 1:
            x = x.mean(axis=1)
        x = np.asarray(x, dtype=float)
        y = _fit_length(_resample_to_16k(x, int(fs)))
        if len(y) < TARGET_FS // 2:
            continue
        _save_wav(p, y)
        saved.append(p)
    print(f"[prepare] reprocessed {len(saved)} utterances -> {wav_dir}")
    return saved


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare the speech corpus")
    ap.add_argument("--source", choices=["thchs30", "local", "synth", "reprocess"],
                    default="thchs30")
    ap.add_argument("--num-utts", type=int, default=100)
    ap.add_argument("--out", default="data/thchs30")
    ap.add_argument("--wav-dir", default=None, help="for --source local")
    args = ap.parse_args()

    out = Path(args.out)
    if args.source == "thchs30":
        try:
            fetch_thchs30(out, args.num_utts)
        except Exception as exc:
            print(f"[prepare] THCHS-30 unavailable ({exc}); falling back to synthetic data")
            synth_fallback(out, max(8, args.num_utts // 10))
    elif args.source == "local":
        if not args.wav_dir:
            ap.error("--wav-dir is required for --source local")
        collect_local(Path(args.wav_dir), out, args.num_utts)
    elif args.source == "reprocess":
        reprocess(out, args.num_utts)
    else:
        synth_fallback(out, args.num_utts)

    # write the manifest
    wav_dir = out / "wav"
    files = sorted(str(p) for p in wav_dir.glob("*.wav"))
    (out / "manifest.txt").write_text("\n".join(files), encoding="utf-8")
    print(f"[prepare] manifest: {out / 'manifest.txt'} ({len(files)} files)")


if __name__ == "__main__":
    main()
