"""Evaluate audible pseudonymization and exact file restoration on synthetic labels."""

import argparse
import csv
from hashlib import sha256
from io import BytesIO
import json
import numpy as np
from pathlib import Path

from audio_privacy import decode_wav
from evaluate_asr import contains_phrase, tokens, word_edits
from spoken_alias import replace, restore, unpack


DATA = Path(__file__).resolve().parent / "evaluation"
DEMO_PASSWORD = "spoken-alias-public-demo-2026"


def digest(raw):
    return sha256(raw).hexdigest()


def measure(plan, transcript):
    words = tokens(transcript)
    reference = tokens(plan["context"].replace("[MASK]", plan["alias"]))
    return {"original_hit": contains_phrase(words, tokens(plan["keyword"])),
            "alias_hit": contains_phrase(words, tokens(plan["alias"])),
            "alias_edits": word_edits(reference, words), "alias_words": len(reference)}


def aggregate(rows):
    results = {}
    for model in ("whisper", "vosk"):
        for condition in ("original", "replaced", "restored"):
            group = [row for row in rows if (row["model"], row["condition"]) == (model, condition)]
            results[model + "/" + condition] = {
                "samples": len(group), "original_hits": sum(row["original_hit"] for row in group),
                "alias_hits": sum(row["alias_hit"] for row in group),
                "sentence_wer_to_alias_reference": sum(row["alias_edits"] for row in group) / sum(row["alias_words"] for row in group)}
    return results


def verify_audio(original, carrier, info):
    public, payload = unpack(carrier)
    source, output = decode_wav(original), decode_wav(public)
    a, b, n = info["first"], info["last"], info["alias_frames"]
    assert len(payload) == info["payload"]
    assert output.frames == source.frames - (b - a) + n
    assert source.pcm[:2*a] == output.pcm[:2*a]
    assert source.pcm[2*b:] == output.pcm[2*(a+n):]
    restored = restore(carrier, DEMO_PASSWORD)
    assert restored == original
    return restored


def evaluate(whisper_path, vosk_path, output, use_silence=True):
    from audio_transport import _decoded_wav
    from automatic_privacy import models
    from evaluate_attenuation import transcribe_whisper
    from evaluate_natural import transcribe

    whisper, vosk = models(whisper_path, vosk_path)
    aliases = DATA / "spoken_aliases"
    cases = json.loads((DATA / "corpus/manifest.json").read_text(encoding="utf-8"))["cases"]
    plan = json.loads((aliases / "plan.json").read_text(encoding="utf-8"))
    rows, files = [], []
    output.mkdir(parents=True, exist_ok=False)
    for case, item in zip(cases, plan, strict=True):
        key = case["id"]
        assert key == item["id"] and case["phrase"] == item["keyword"]
        original = (DATA / "corpus" / case["file"]).read_bytes()
        assert digest(original) == case["sha256"]
        spoken = (aliases / (key + ".wav")).read_bytes()
        carrier, info = replace(original, spoken, item["start"], item["end"], DEMO_PASSWORD,
                                use_silence=use_silence)
        restored = verify_audio(original, carrier, info)
        clean, _ = unpack(carrier)
        baseline = np.frombuffer(decode_wav(clean).pcm, dtype="<i2").astype(np.float64)
        delta = np.frombuffer(decode_wav(carrier).pcm, dtype="<i2") - baseline
        info["extra_bytes"] = len(carrier) - len(clean)
        info["peak_change"] = int(np.max(np.abs(delta)))
        info["embedding_snr_db"] = float(20 * np.log10(np.linalg.norm(baseline) / np.linalg.norm(delta))) if delta.any() else None
        (output / (key + ".wav")).write_bytes(carrier)
        files.append({"id": key, "spoken_sha256": digest(spoken), "carrier_sha256": digest(carrier),
                      "restored_sha256": digest(restored), **info})
        for condition, data in (("original", original), ("replaced", carrier), ("restored", restored)):
            wav = _decoded_wav(BytesIO(data), 16000)
            for name, text in (("whisper", transcribe_whisper(whisper, wav)), ("vosk", transcribe(vosk, wav))):
                rows.append({"id": key, "model": name, "condition": condition, "transcript": text, **measure(item, text)})
        print(key, info["mode"], flush=True)
    with (output / "cases.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    summary = {"scope": "audible SAPI replacement on synthetic labels, MFA reference alignment",
               "recognition": aggregate(rows), "files": files}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary["recognition"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--whisper-model", type=Path, required=True)
    parser.add_argument("--vosk-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--disable-silence", action="store_true", help="Run the baseline carrier path")
    args = parser.parse_args()
    evaluate(args.whisper_model, args.vosk_model, args.output, not args.disable_silence)
