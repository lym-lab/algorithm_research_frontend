"""Reproducible split and bit metrics, independent of the model runtime."""

import hashlib
import random


CODECS = ("encodec", "dac")
CASCADE = {"encodec-dac": ("encodec", "dac"), "dac-encodec": ("dac", "encodec")}
BITS = 30


def seed_for(name, seed):
    return int.from_bytes(hashlib.sha256(f"{seed}/{name}".encode()).digest()[:8], "big")


def split_groups(groups, seed):
    groups = sorted(set(groups))
    if len(groups) < 3:
        raise ValueError("At least three distinct split groups are required")
    random.Random(seed).shuffle(groups)
    held_out = max(1, len(groups) // 10)
    tags = ["test"] * held_out + ["val"] * held_out
    tags += ["train"] * (len(groups) - len(tags))
    return dict(zip(groups, tags))


def score(rows):
    matched = total = exact = clips = 0
    for expected, predicted in rows:
        if len(expected) != BITS or len(predicted) != BITS:
            raise ValueError(f"Each message must contain {BITS} bits")
        hits = sum(a == b for a, b in zip(expected, predicted))
        matched += hits
        total += BITS
        exact += hits == BITS
        clips += 1
    if not clips:
        raise ValueError("Cannot score an empty split")
    return dict(clips=clips, correct_bits=matched, total_bits=total, exact_clips=exact,
                bit_accuracy=matched / total, attribution_accuracy=exact / clips)
