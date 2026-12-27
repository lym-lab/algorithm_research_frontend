"""Embed a real input with the existing A076 algorithm and save its paired key."""
import argparse
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'algorithm_source'))
from crop_extract import m_sequence
from watermark import embed, read_wav, read_bits, write_wav, write_bits, chaotic_mask


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('watermark', type=Path)
    parser.add_argument('output_directory', type=Path)
    args = parser.parse_args()
    # Refuse accidental replacement of an earlier sample/key pair.
    args.output_directory.mkdir(parents=True, exist_ok=False)
    bits = read_bits(args.watermark)
    marked = embed(read_wav(args.reference), bits)
    key = bits ^ chaotic_mask() ^ m_sequence(np.ones(13, dtype=np.uint8))
    write_wav(args.output_directory / 'marked.wav', marked)
    write_bits(args.output_directory / 'key.txt', key)
    print(args.output_directory)


if __name__ == '__main__':
    main()
