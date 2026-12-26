"""Offline version of the web demonstration."""
import argparse
from pathlib import Path

from .pipeline import InputError, MAX_BYTES, process_wav


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output_dir", type=Path, help="A new directory for the three results")
    parser.add_argument("--seed", type=int, default=37032)
    parser.add_argument("--selection", choices=("stored", "reselect"), default="stored")
    args = parser.parse_args()
    try:
        with args.input.open("rb") as src:
            files, report = process_wav(src.read(MAX_BYTES + 1), seed=args.seed, selection=args.selection)
        args.output_dir.mkdir(parents=True, exist_ok=False)
        for name, contents in files.items():
            (args.output_dir / name).write_bytes(contents)
    except (InputError, OSError) as exc:
        parser.error(str(exc))
    print(f"α={report['alpha']:.6g}  SNR={report['snr_db']:.2f} dB  "
          f"BER={report['ber_percent']:.2f}%  NC={report['nc']:.4f}")


if __name__ == "__main__":
    main()
