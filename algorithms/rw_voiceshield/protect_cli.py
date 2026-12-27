"""Command-line interface for RW-VoiceShield audio protection and verification."""

import argparse
import json
from pathlib import Path

from engine import VoiceShieldService, encode_wav_bytes, read_audio_16k


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protected", type=Path, required=True, help="Protected speaker reference WAV/MP3/OGG")
    parser.add_argument("--content", type=Path, required=True, help="Content utterance audio for VC verification")
    parser.add_argument("--alternate", type=Path, required=True, help="Alternate speaker reference audio")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/cli_demo"))
    parser.add_argument("--model", choices=("pcs_w", "pmse_w", "pcs_b", "eot_pcs_w"), default="pcs_w")
    parser.add_argument("--snr-db", type=float, default=20.0)
    parser.add_argument("--channel", choices=("clean", "mp3", "opus", "resample_8k", "lowpass_3k4", "awgn_20db", "spectral_gate"), default="clean")
    parser.add_argument("--no-vc", action="store_true", help="Skip FreeVC synthesis and only generate protected audio")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    svc = VoiceShieldService(None if args.device == "auto" else args.device)
    res = svc.run_full_demo(
        model_id=args.model,
        protected_wav=read_audio_16k(args.protected),
        content_wav=read_audio_16k(args.content),
        alternate_wav=read_audio_16k(args.alternate),
        snr_db=args.snr_db,
        channel=args.channel,
        run_vc=not args.no_vc,
    )

    import base64
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for role, b64 in res["audio_wav_base64"].items():
        if b64:
            (args.output_dir / f"{role}.wav").write_bytes(base64.b64decode(b64))
    (args.output_dir / "diagnostic.png").write_bytes(base64.b64decode(res["plot_png_base64"]))
    summary = {k: v for k, v in res.items() if k not in ("audio_wav_base64", "plot_png_base64")}
    (args.output_dir / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
