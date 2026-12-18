"""Offline independent evaluation of the authors' three published Common Voice triplets."""

import argparse
import csv
from hashlib import sha256
from importlib.metadata import version
from itertools import groupby
import json
from pathlib import Path
from statistics import mean

import numpy as np

from evaluate_asr import tokens, word_edits


DATA = Path(__file__).resolve().parent / "evaluation" / "author_samples"
MODEL_SHA = "cd5040c147381580ed73258143dd8e0c28e800a09e74ee42ee2b3e8cb4d760a3"
REVISION = "a19f851b3d42865797e410752b4c570c871e4825"


def load_cases(folder):
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    for case in manifest["cases"]:
        clips = {}
        for condition, file in case["files"].items():
            wav = (folder / file["name"]).read_bytes()
            if sha256(wav).hexdigest() != file["sha256"]:
                raise ValueError("Unexpected file digest for " + file["name"])
            clips[condition] = wav
        yield case, clips


def wav2vec(weights, vocab):
    import onnxruntime as ort
    from evaluate_audio_quality import floats

    if sha256(weights.read_bytes()).hexdigest() != MODEL_SHA:
        raise ValueError("Unexpected wav2vec2 model")
    mapping = json.loads(vocab.read_text(encoding="utf-8"))
    symbols = {value: key for key, value in mapping.items()}
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(weights), options, providers=["CPUExecutionProvider"])

    def recognize(wav):
        signal = floats(wav)
        normalized = (signal - signal.mean()) / np.sqrt(signal.var() + 1e-7)
        inputs = {"input_values": normalized[None].astype(np.float32)}
        if any(item.name == "attention_mask" for item in session.get_inputs()):
            inputs["attention_mask"] = np.ones((1, len(signal)), dtype=np.int64)
        logits = session.run(None, inputs)[0][0]
        labels = [symbols[int(k)] for k, _ in groupby(logits.argmax(axis=1)) if k != mapping["<pad>"]]
        return "".join(labels).replace("|", " ").strip().lower()

    return recognize


def score(case, text):
    hypothesis = tokens(text)
    result = {"old_hit": case["old"] in hypothesis, "new_hit": case["new"] in hypothesis}
    for key in ("original", "expected"):
        reference = tokens(case[key])
        result[key + "_edits"] = word_edits(reference, hypothesis)
        result[key + "_words"] = len(reference)
    return result


def summarize(rows, quality):
    summary = {"scope": "3 public author-selected examples, local CPU recognition", "models": {}, "quality": {}}
    for model in sorted({row["model"] for row in rows}):
        subset = [row for row in rows if row["model"] == model]
        groups = {}
        for condition in ("clean", "protected", "recovered"):
            selected = [row for row in subset if row["condition"] == condition]
            stats = {"old_hits": sum(row["old_hit"] for row in selected),
                     "new_hits": sum(row["new_hit"] for row in selected)}
            for key in ("original", "expected"):
                stats[key + "_exact"] = sum(row[key + "_edits"] == 0 for row in selected)
                stats[key + "_wer"] = sum(row[key + "_edits"] for row in selected) / sum(row[key + "_words"] for row in selected)
            groups[condition] = stats
        clean = {row["id"]: tokens(row["text"]) for row in subset if row["condition"] == "clean"}
        groups["recovered_matches_clean"] = sum(tokens(row["text"]) == clean[row["id"]] for row in subset
                                                if row["condition"] == "recovered")
        summary["models"][model] = groups
    for condition in ("protected", "recovered"):
        selected = [row for row in quality if row["condition"] == condition]
        summary["quality"][condition] = {}
        for field in ("snr_db", "si_sdr_db", "stoi", "pesq_wb"):
            finite = [row[field] for row in selected if row[field] is not None]
            summary["quality"][condition][field] = mean(finite) if finite else None
    return summary


def evaluate(args):
    from pesq import pesq
    from pystoi import stoi
    from automatic_privacy import models
    from evaluate_attenuation import transcribe_whisper
    from evaluate_audio_quality import floats, _signal_metrics
    from evaluate_natural import transcribe

    whisper, vosk = models(args.whisper, args.vosk)
    engines = {"whisper": lambda wav: transcribe_whisper(whisper, wav),
               "vosk": lambda wav: transcribe(vosk, wav)}
    if args.wav2vec:
        engines["wav2vec2"] = wav2vec(args.wav2vec, args.vocab)
    rows, quality, controls = [], [], []
    for case, clips in load_cases(args.audio):
        if args.local_control:
            from automatic_privacy import seal
            from evaluate_reference_free import _fallback_location
            from reversible_attenuation import recover_carrier

            password = "published-audio-control-2026"
            span = _fallback_location(vosk, clips["clean"], case["old"])
            carrier, mode, intervals = seal(clips["clean"], [span], password, 40)
            clips["protected"] = carrier
            clips["recovered"] = recover_carrier(carrier, password)
            controls.append({"id": case["id"], "storage": mode, "start_frame": intervals[0].first,
                             "end_frame": intervals[0].last, "exact": clips["clean"] == clips["recovered"]})
        original = floats(clips["clean"])
        for condition, wav in clips.items():
            for model, recognize in engines.items():
                text = recognize(wav)
                rows.append({"id": case["id"], "model": model, "condition": condition,
                             "text": text, **score(case, text)})
                print(case["id"], condition, model, text, flush=True)
            if condition == "clean":
                continue
            audio = floats(wav)
            delta = np.rint((audio - original) * 32768).astype(np.int32)
            quality.append({"id": case["id"], "condition": condition, "frames": len(audio),
                            "changed_samples": int(np.count_nonzero(delta)), "max_pcm_error": int(np.abs(delta).max()),
                            **_signal_metrics(original, audio), "stoi": float(stoi(original, audio, 16000)),
                            "pesq_wb": float(pesq(16000, original, audio, "wb"))})
    summary = summarize(rows, quality)
    if args.local_control:
        summary["scope"] = "Local reversible mute, Vosk word timestamps with 40 ms per side on author clean inputs"
        summary["controls"] = controls
    summary["packages"] = {name: version(name) for name in ("numpy", "vosk", "faster-whisper", "onnxruntime", "pesq", "pystoi")}
    summary["model_details"] = {"whisper": "tiny.en int8", "vosk": args.vosk.name}
    if args.wav2vec:
        summary["model_details"]["wav2vec2"] = {"repository": "Xenova/wav2vec2-base-960h", "revision": REVISION,
                                                "sha256": MODEL_SHA, "decoding": "greedy CTC, no language model"}
    args.output.mkdir(parents=True, exist_ok=False)
    for name, records in (("recognition", rows), ("quality", quality)):
        with (args.output / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=records[0])
            writer.writeheader()
            writer.writerows(records)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-control", action="store_true")
    for field in ("audio", "whisper", "vosk", "output", "wav2vec", "vocab"):
        parser.add_argument("--" + field, type=Path, required=field not in ("wav2vec", "vocab"))
    args = parser.parse_args()
    if args.wav2vec and not args.vocab:
        parser.error("Supply --vocab with --wav2vec")
    evaluate(args)
