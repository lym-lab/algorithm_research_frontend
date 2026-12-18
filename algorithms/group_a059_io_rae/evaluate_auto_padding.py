"""Test the protection and public-word tradeoff of small automatic-mask margins."""

import argparse
import csv
import json
from pathlib import Path

from vosk import Model, SetLogLevel

from audio_privacy import decode_wav, protect, recover
from evaluate_heldout import _score, samples
from evaluate_natural import FIXTURE_PASSWORD, transcribe
from evaluate_paper_components import EVALUATION
from locate_phrase import padded_interval


MARGINS = (0, 40, 80)


def _cohort(manifest, trace, name, verifier):
    with trace.open(encoding="utf-8-sig", newline="") as stream:
        previous = {row["id"]: row for row in csv.DictReader(stream)}
    for _, case, wav in samples(manifest):
        row = previous[case["id"]]
        if row["status"] != "located":
            continue
        span = {"start": float(row["start_s"]), "end": float(row["end_s"])}
        audio = decode_wav(wav)
        for margin in MARGINS:
            start, end = (row["start_s"], row["end_s"]) if margin == 0 else padded_interval(audio, span, margin)
            masked, package = protect(wav, start, end, FIXTURE_PASSWORD)
            assert recover(masked, package, FIXTURE_PASSWORD) == wav
            text = transcribe(verifier, masked)
            score = _score(case, "located", "mute", "vosk", text)
            yield {"cohort": name, "id": case["id"], "speaker": case["speaker"], "margin_ms_per_side": margin,
                   "locator": row["locator_source"], "start_s": start, "end_s": end,
                   "full_phrase_hit": score["full_phrase_hit"], "any_target_word": score["any_target_word"],
                   "public_edits": score["public_edits"], "public_words": score["public_words"],
                   "byte_exact_recovery": True, "transcript": text,
                   "prior_zero_margin_transcript_agrees": text == row["protected_vosk_transcript"] if margin == 0 else None}


def evaluate(vosk_model, output):
    SetLogLevel(-1)
    verifier = Model(str(vosk_model.resolve()))
    test_sets = (("test_clean", "heldout", "reference_free_fallback"), ("test_other", "heldout_other", "reference_free_other"))
    rows = [row for cohort, source, previous in test_sets for row in _cohort(
        EVALUATION / source / "manifest.json", EVALUATION / previous / "cases.csv", cohort, verifier)]
    zero_rows = [row for row in rows if row["margin_ms_per_side"] == 0]
    summary = {"locator": "frozen automatic word intervals, zero or bounded symmetric padding",
               "verifier": vosk_model.name, "zero_margin_transcripts_matching_prior_run": sum(
                   row["prior_zero_margin_transcript_agrees"] for row in zero_rows),
               "zero_margin_transcripts_checked": len(zero_rows), "cohorts": {}}
    for cohort in ("test_clean", "test_other", "combined"):
        conditions = {}
        for margin in MARGINS:
            group = [r for r in rows if r["margin_ms_per_side"] == margin and
                     (r["cohort"] == cohort or cohort == "combined")]
            conditions[margin] = {"samples": len(group), "full_phrase_hits": sum(r["full_phrase_hit"] for r in group),
                                  "samples_with_any_target_word": sum(r["any_target_word"] for r in group),
                                  "public_edits": sum(r["public_edits"] for r in group),
                                  "public_words": sum(r["public_words"] for r in group),
                                  "byte_exact_recoveries": sum(r["byte_exact_recovery"] for r in group)}
        summary["cohorts"][cohort] = conditions
    output.mkdir(parents=True, exist_ok=True)
    with (output / "cases.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vosk-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=EVALUATION / "auto_padding")
    args = parser.parse_args()
    evaluate(args.vosk_model, args.output)
