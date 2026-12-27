from pathlib import Path
import os
import sys

import torch

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from IMSToucan.Preprocessing.TextFrontend import ArticulatoryCombinedTextFrontend

CASES = [
    ("jɛs", True),
    ("jɛs.", True),
    ("yes", False),
    ("YES", False),
]


def main():
    tf = ArticulatoryCombinedTextFrontend(language="en", add_silence_to_end=True)

    for text, is_phoneme in CASES:
        phones = text if is_phoneme else tf.get_phone_string(
            text=text,
            include_eos_symbol=True,
            for_feature_extraction=True,
        )
        vec = tf.string_to_tensor(text, input_phonemes=is_phoneme)
        print(f"\n[CASE] input={text!r}, phonemes={phones!r}")
        print(f"  vector_shape={tuple(vec.shape)}")
        for index, char in enumerate(phones):
            row = vec[index]
            active = [int(i) for i in torch.where(row != 0)[0]]
            print(f"  {index:02d} {char!r}: active={active}")


if __name__ == "__main__":
    main()
