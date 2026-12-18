"""Replay a real LibriSpeech case, then recover with a user-supplied password."""

import argparse
from getpass import getpass
from hashlib import sha256
from pathlib import Path

from audio_privacy import MAX_WAV, decode_wav, interval_frames, read_limited
from bounded_alias_recovery import MAX_BITS, restore_alias, seal_alias
from evaluate_bounded_alias import check_samples
from evaluate_real_aliases import DATA, read
from spoken_alias import MAX_CARRIER, replace, restore


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    demo = actions.add_parser("demo", help="Replay a stored MFA and Qwen selection on a real utterance")
    demo.add_argument("case", help="LibriSpeech ID such as 3575-170457-0032")
    edit = actions.add_parser("replace", help="Supply original and spoken alias as canonical mono PCM16 at 16 kHz")
    edit.add_argument("original", type=Path)
    edit.add_argument("spoken", type=Path)
    edit.add_argument("start", help="Start in seconds")
    edit.add_argument("end", help="End in seconds")
    reverse = actions.add_parser("restore")
    reverse.add_argument("carrier", type=Path)
    for action in (demo, edit, reverse):
        action.add_argument("output", type=Path)
        action.add_argument("--mode", choices=("exact", "bounded", "flac"), default="exact",
                            help="Use the same mode for replacement and recovery")
    args = parser.parse_args()
    password = getpass("Recovery password: ")
    if args.action == "restore":
        carrier = read_limited(args.carrier, MAX_CARRIER)
        if args.mode == "flac":
            from bonus_flac import recover
            result = recover(carrier,password)
        else:
            result = restore(carrier, password) if args.mode == "exact" else restore_alias(carrier, password)
    else:
        if args.action == "demo":
            plans = read(DATA / "real_ranked/plan.json")
            item = next((row for row in plans if row["id"] == args.case), None)
            if item is None:
                parser.error("Unknown case ID")
            name = item["id"] + ".wav"
            source = (DATA / item["cohort"] / name).read_bytes()
            if sha256(source).hexdigest() != item["sha256"]:
                parser.error("Invalid source hash")
            spoken = (DATA / "real_ranked" / name).read_bytes()
            start, end = item["start"], item["end"]
            print(item["keyword"], "->", item["alias"])
        else:
            source = read_limited(args.original, MAX_WAV)
            spoken = read_limited(args.spoken, MAX_WAV)
            start, end = args.start, args.end
        if args.mode == "flac":
            from bonus_flac import pack, recover
            from spoken_alias import unpack
            carrier, _ = replace(source, spoken, start, end, password, predictive=True)
            result = pack(carrier)
            if recover(result,password) != source:
                raise ValueError("FLAC recovery mismatch")
            print("Verified exact FLAC, bytes relative to public WAV:",len(result)-len(unpack(carrier)[0]))
        elif args.mode == "exact":
            result, info = replace(source, spoken, start, end, password)
            if restore(result, password) != source:
                raise ValueError("Recovery mismatch")
            print(info["mode"], "verified byte-exact recovery")
        else:
            first, last = interval_frames(decode_wav(source), start, end)
            result, width = seal_alias(source, spoken, first, last, password)
            if result is None:
                parser.error(f"Required {width} bits per sample exceeds limit of {MAX_BITS}")
            restored = restore_alias(result, password)
            peak = check_samples(source, restored, first, last, width)
            print(f"{width} bits per sample, peak recovery error {peak} counts")
    with args.output.open("xb") as stream:
        stream.write(result)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
