"""Validate target-text metrics with ordinary spoken and muted controls."""

import argparse
import csv
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
import json
from pathlib import Path

from audio_privacy import Audio, decode_wav, encode_wav, interval_frames, protect, recover
from evaluate_asr import MODEL_REVISION, contains_phrase, tokens, word_edits


EVALUATION = Path(__file__).resolve().parent / "evaluation"
RATE = 16000
CONDITIONS = ("original", "muted", "audible_target")


def _make_wav(pcm):
    return encode_wav(Audio(RATE, 1, len(pcm) // 2, pcm), pcm)


def _verify_fixture(path, expected):
    wav = path.read_bytes()
    if sha256(wav).hexdigest() != expected:
        raise ValueError(f"Audio fixture does not match its manifest: {path.name}")
    return wav


def _variants(original, target_recording, timing):
    from audio_transport import _decoded_wav
    from evaluate_natural import FIXTURE_PASSWORD

    target_audio = decode_wav(target_recording)
    if target_audio.rate != RATE or target_audio.channels != 1:
        raise ValueError("The spoken control must use 16 kHz mono PCM")
    original = _decoded_wav(BytesIO(original), RATE)
    raw = decode_wav(original)
    start, end = timing["start"], timing["end"]
    first, last = interval_frames(raw, start, end)
    begin, finish = first * raw.frame_size, last * raw.frame_size
    muted, recovery = protect(original, start, end, FIXTURE_PASSWORD)
    assert recover(muted, recovery, FIXTURE_PASSWORD) == original
    muted_pcm = decode_wav(muted).pcm
    gap = bytes(int(0.12 * RATE) * 2)
    target_pcm = gap + target_audio.pcm + gap
    spoken = _make_wav(raw.pcm[:begin] + target_pcm + raw.pcm[finish:])
    return {"original": (original, _make_wav(raw.pcm[begin:finish])),
            "muted": (muted, _make_wav(muted_pcm[begin:finish])),
            "audible_target": (spoken, _make_wav(target_pcm))}


def _measure(target, reference, sentence, excerpt):
    return {"target_phrase_hit": contains_phrase(tokens(sentence), target),
            "target_span_edits": word_edits(target, tokens(excerpt)), "target_span_words": len(target),
            "target_sentence_edits": word_edits(reference, tokens(sentence)), "target_sentence_words": len(reference)}


def _scoring_checks():
    phrase = ["amber", "kite"]
    reference = ["the", "label", "is", *phrase]
    exact = _measure(phrase, reference, "The label is amber kite.", "Amber kite")
    assert exact["target_phrase_hit"] and exact["target_span_edits"] == exact["target_sentence_edits"] == 0
    partial = _measure(phrase, reference, "The label is amber cloud.", "amber cloud")
    assert not partial["target_phrase_hit"] and partial["target_span_edits"] == 1 and partial["target_sentence_edits"] == 1
    silent = _measure(phrase, reference, "The label is", "")
    assert not silent["target_phrase_hit"] and silent["target_span_edits"] == 2 and silent["target_sentence_edits"] == 2
    inserted = _measure(phrase, reference, "Here, the label is amber kite now", "an amber kite now")
    assert inserted["target_phrase_hit"] and inserted["target_span_edits"] == 2 and inserted["target_sentence_edits"] == 2
    return ["exact", "one_substitution", "empty_span", "extra_words"]


def evaluate(controls, whisper_path, vosk_path, output):
    from vosk import Model, SetLogLevel

    from evaluate_attenuation import transcribe_whisper
    from evaluate_natural import transcribe
    from locate_phrase import load_locator

    checks = _scoring_checks()
    originals = EVALUATION / "corpus"
    original_cases = {item["id"]: item for item in json.loads((originals / "manifest.json").read_text(encoding="utf-8"))["cases"]}
    manifest = json.loads((controls / "manifest.json").read_text(encoding="utf-8-sig"))
    whisper = load_locator(whisper_path)
    SetLogLevel(-1)
    vosk = Model(str(vosk_path.resolve()))
    recognizers = {"whisper": lambda wav: transcribe_whisper(whisper, wav), "vosk": lambda wav: transcribe(vosk, wav)}
    rows = []
    for control in manifest["cases"]:
        case = original_cases[control["id"]]
        original = _verify_fixture(originals / case["file"], case["sha256"])
        spoken = _verify_fixture(controls / control["spoken_wav"], control["sha256"])
        source, original_phrase, target = tokens(case["reference"]), tokens(case["phrase"]), tokens(control["target"])
        starts = [index for index in range(len(source) - len(original_phrase) + 1)
                  if source[index:index + len(original_phrase)] == original_phrase]
        assert len(starts) == 1 and not contains_phrase(source, target)
        start = starts[0]
        reference = source[:start] + target + source[start + len(original_phrase):]
        for condition, (wav, excerpt) in _variants(original, spoken, case).items():
            for name, recognize in recognizers.items():
                sentence, segment = recognize(wav), recognize(excerpt)
                rows.append({"id": case["id"], "recognizer": name, "condition": condition, "target": " ".join(target),
                             "target_sentence_reference": " ".join(reference), "utterance_transcript": sentence,
                             "segment_transcript": segment, **_measure(target, reference, sentence, segment)})
        print(f"{case['id']}: three controls scored", flush=True)

    summary = {"controls": len(manifest["cases"]), "scope": "scoring calibration with actual audible target speech",
               "tts_voice": manifest["tts_voice"], "sample_rate": RATE, "whisper_revision": MODEL_REVISION,
               "whisper_version": version("faster-whisper"), "vosk_version": version("vosk"),
               "exact_recovery_checks": len(manifest["cases"]), "scoring_unit_checks": checks,
               "tsr_definition": "fraction of utterances whose full transcript contains the complete target phrase",
               "twer_local_definition": "micro WER on ASR transcripts of the predetermined target time span",
               "target_sentence_wer_definition": "micro WER on whole utterances against the substituted reference",
               "recognizers": {}}
    for name in recognizers:
        summary["recognizers"][name] = {}
        for condition in CONDITIONS:
            group = [row for row in rows if row["condition"] == condition and row["recognizer"] == name]
            hits = sum(row["target_phrase_hit"] for row in group)
            summary["recognizers"][name][condition] = {"samples": len(group), "target_phrase_hits": hits,
                "tsr_control": hits / len(group),
                "twer_span_control": sum(row["target_span_edits"] for row in group) / sum(row["target_span_words"] for row in group),
                "target_sentence_wer": sum(row["target_sentence_edits"] for row in group) / sum(row["target_sentence_words"] for row in group)}
    output.mkdir(parents=True, exist_ok=True)
    with (output / "cases.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--whisper-model", type=Path, required=True)
    parser.add_argument("--vosk-model", type=Path, required=True)
    parser.add_argument("--controls", type=Path, default=EVALUATION / "target_metric_fixtures")
    parser.add_argument("--output", type=Path, default=EVALUATION / "target_metric_controls")
    args = parser.parse_args()
    evaluate(args.controls, args.whisper_model, args.vosk_model, args.output)
