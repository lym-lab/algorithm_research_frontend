import os
import sys
import math
import shutil
import argparse
import subprocess
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torchaudio.functional as AF
import soundfile as sf


os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

ATTACKS_11: List[str] = [
    "NoAttack",
    "MP3-128",
    "AAC-96",
    "scale-0.5",
    "Resamp-16k",
    "BP-0.3-8k",
    "LP-3k",
    "Noise-20dB",
    "Noise-10dB",
    "Noise-5dB",
    "Echo",
]


def _safe_name(s: str) -> str:
    return s.replace(" ", "_").replace("/", "_").replace("\\", "_").replace(":", "_")


def load_mono_wav(path: str) -> Tuple[np.ndarray, int]:

    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    x = np.clip(x, -1.0, 1.0)
    return x, int(sr)


def save_wav(path: str, x: np.ndarray, sr: int) -> None:

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    x = np.clip(x, -1.0, 1.0)
    sf.write(path, x, sr, subtype="PCM_16")


def which_ffmpeg() -> str:

    from shutil import which
    exe = which("ffmpeg")
    if exe is None:
        raise RuntimeError(
            "ffmpeg was not found. Install ffmpeg and add it to PATH so it can be run from the command line."
        )
    return exe


class Attacker:


    def __init__(self):
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


    @staticmethod
    def scale(x: torch.Tensor, factor: float) -> torch.Tensor:
        return torch.clamp(x * factor, -1.0, 1.0)

    @staticmethod
    def resamp_16k(x: torch.Tensor, sr: int) -> Tuple[torch.Tensor, int]:

        if sr == 16000:
            return x, sr
        x_1xt = x.unsqueeze(0)
        y16 = AF.resample(x_1xt, sr, 16000).squeeze(0)
        y = AF.resample(y16.unsqueeze(0), 16000, sr).squeeze(0)
        return torch.clamp(y, -1.0, 1.0), sr

    @staticmethod
    def lowpass_3k(x: torch.Tensor, sr: int) -> torch.Tensor:

        y = AF.lowpass_biquad(x, sr, cutoff_freq=3000.0)
        return torch.clamp(y, -1.0, 1.0)

    @staticmethod
    def bandpass_0p3_8k(x: torch.Tensor, sr: int) -> torch.Tensor:

        y = AF.highpass_biquad(x, sr, cutoff_freq=300.0)
        y = AF.lowpass_biquad(y, sr, cutoff_freq=8000.0)
        return torch.clamp(y, -1.0, 1.0)

    @staticmethod
    def noise_snr(x: torch.Tensor, snr_db: float) -> torch.Tensor:

        eps = 1e-12
        rms = torch.sqrt(torch.mean(x * x) + eps)
        noise = torch.randn_like(x)
        noise_rms = torch.sqrt(torch.mean(noise * noise) + eps)

        target_noise_rms = rms / (10.0 ** (snr_db / 20.0))
        noise = noise * (target_noise_rms / (noise_rms + eps))
        y = x + noise
        return torch.clamp(y, -1.0, 1.0)

    @staticmethod
    def echo(x: torch.Tensor, sr: int, delay_s: float = 0.2, decay: float = 0.3) -> torch.Tensor:

        delay = int(sr * delay_s)
        if delay <= 0 or delay >= x.numel():
            return x
        y = x.clone()
        y[delay:] = y[delay:] + decay * x[:-delay]
        return torch.clamp(y, -1.0, 1.0)


    @staticmethod
    def _codec_attack_ffmpeg(in_wav: str, out_wav: str, codec: str, bitrate: str) -> None:
        ffmpeg = which_ffmpeg()
        out_wav = str(Path(out_wav).resolve())
        tmp_dir = Path(out_wav).parent
        tmp_dir.mkdir(parents=True, exist_ok=True)

        stem = Path(out_wav).stem
        if codec == "mp3":
            tmp_encoded = tmp_dir / f"{stem}.tmp.mp3"

            cmd1 = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
                    "-i", in_wav, "-c:a", "libmp3lame", "-b:a", bitrate, str(tmp_encoded)]

            cmd2 = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
                    "-i", str(tmp_encoded), "-c:a", "pcm_s16le", out_wav]
        elif codec == "aac":
            tmp_encoded = tmp_dir / f"{stem}.tmp.m4a"

            cmd1 = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
                    "-i", in_wav, "-c:a", "aac", "-b:a", bitrate, str(tmp_encoded)]

            cmd2 = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
                    "-i", str(tmp_encoded), "-c:a", "pcm_s16le", out_wav]
        else:
            raise ValueError(f"Unknown codec: {codec}")

        subprocess.run(cmd1, check=True)
        subprocess.run(cmd2, check=True)
        try:
            tmp_encoded.unlink(missing_ok=True)
        except Exception:
            pass


    def attack_waveform(self, x: torch.Tensor, sr: int, attack: str) -> Tuple[torch.Tensor, int]:

        a = attack.lower()

        if a in ("noattack", "no_attack", "none", "identity", "no attack"):
            return x, sr

        if a == "scale-0.5":
            return self.scale(x, 0.5), sr

        if a in ("resamp-16k", "resamp_16k"):
            return self.resamp_16k(x, sr)

        if a in ("bp-0.3-8k", "bandpass-0.3-8k"):
            return self.bandpass_0p3_8k(x, sr), sr

        if a in ("lp-3k", "lowpass-3k"):
            return self.lowpass_3k(x, sr), sr

        if a in ("noise-20db", "noise20db"):
            return self.noise_snr(x, 20.0), sr

        if a in ("noise-10db", "noise10db"):
            return self.noise_snr(x, 10.0), sr

        if a in ("noise-5db", "noise5db"):
            return self.noise_snr(x, 5.0), sr

        if a == "echo":
            return self.echo(x, sr, delay_s=0.2, decay=0.3), sr

        raise ValueError(f"Unknown waveform attack: {attack}")

    def attack_file(self, in_wav: str, out_wav: str, attack: str) -> None:

        attack_l = attack.lower()


        if attack_l in ("noattack", "no_attack", "none", "identity", "no attack"):
            Path(out_wav).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(in_wav, out_wav)
            return


        if attack_l == "mp3-128":
            self._codec_attack_ffmpeg(in_wav, out_wav, codec="mp3", bitrate="128k")
            return

        if attack_l == "aac-96":
            self._codec_attack_ffmpeg(in_wav, out_wav, codec="aac", bitrate="96k")
            return


        x_np, sr = load_mono_wav(in_wav)
        x = torch.from_numpy(x_np).to(self.device)
        y, sr_out = self.attack_waveform(x, sr, attack)
        y_np = y.detach().cpu().numpy()
        save_wav(out_wav, y_np, sr_out)


def run_one_file(in_wav: str, out_dir: str, dnsmos_personalized: bool = False) -> List[Dict]:

    in_wav = str(Path(in_wav).resolve())
    out_dir = str(Path(out_dir).resolve())
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    from utils.metrics import compute_metrics

    attacker = Attacker()
    stem = Path(in_wav).stem

    results: List[Dict] = []

    for attack in ATTACKS_11:
        out_wav = str(Path(out_dir) / f"{stem}__{_safe_name(attack)}.wav")


        attacker.attack_file(in_wav, out_wav, attack)


        m = compute_metrics(in_wav, out_wav, dnsmos_personalized=dnsmos_personalized)

        row = {"Attack": attack, **m, "out_wav": out_wav}
        results.append(row)

        print(f"[{attack:<10}] {m}")

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Run 11 fixed attacks and print PESQ/STOI/DNSMOS using utils/metrics.py"
    )
    parser.add_argument("--in-wav", type=str, required=True, help="Input WAV used as the reference and attack source")
    parser.add_argument("--out-dir", type=str, required=True, help="Output directory for attacked WAV files")
    parser.add_argument("--pdnsmos", action="store_true", help="Use personalized DNSMOS (default: False)")
    args = parser.parse_args()

    run_one_file(args.in_wav, args.out_dir, dnsmos_personalized=args.pdnsmos)


if __name__ == "__main__":
    main()
