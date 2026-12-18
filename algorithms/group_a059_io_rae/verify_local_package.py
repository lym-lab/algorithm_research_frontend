"""Offline acceptance checks for the local course bundle and its recorded results."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path

from audio_carrier import create_carrier, recover_carrier
from audio_privacy import decode_wav, interval_frames, protect, recover
from evaluate_asr import contains_phrase, tokens
from audit_phrase_privacy import evaluate as audit_privacy
from evaluate_reversible_attenuation import (
    CONDITIONS as ATTENUATION_CONDITIONS,
    _score as score_attenuation,
    regressions as attenuation_regressions,
    summarize as summarize_attenuation,
)
from evaluate_target_metric_controls import CONDITIONS, RATE, _measure, _scoring_checks
from reversible_signal_fixture import seal_fixture, unseal_fixture


ROOT = Path(__file__).resolve().parent
PASSWORD = "offline-package-check-2026"


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _fixtures(evaluation):
    result = {}
    speakers = set()
    for name in ("corpus", "natural", "heldout", "heldout_other"):
        directory = evaluation / name
        manifest = _json(directory / "manifest.json")
        cases = manifest["cases"]
        assert len({case["id"] for case in cases}) == len(cases)
        for case in cases:
            wav = (directory / case["file"]).read_bytes()
            assert sha256(wav).hexdigest() == case["sha256"], case["id"]
            decode_wav(wav)
        if name != "corpus":
            group = {case["speaker"] for case in cases}
            assert speakers.isdisjoint(group), f"Speaker overlap in {name}"
            speakers.update(group)
        result[name] = len(cases)
    return result


def _audio_round_trip(root):
    wav = (root / "demo" / "sample.wav").read_bytes()
    span = _json(root / "demo" / "sample.json")
    start, end = span["start"], span["end"]
    masked, package = protect(wav, start, end, PASSWORD)
    compact = create_carrier(wav, masked, start, end, PASSWORD)
    assert recover(masked, package, PASSWORD) == recover_carrier(compact, PASSWORD) == wav
    original_audio = decode_wav(wav)
    first, last = interval_frames(original_audio, start, end)
    begin, finish = first * original_audio.frame_size, last * original_audio.frame_size
    processed = decode_wav(masked).pcm
    original = original_audio.pcm
    assert any(original[begin:finish]) and processed[begin:finish] == bytes(finish - begin)
    assert processed[:begin] == original[:begin] and processed[finish:] == original[finish:]
    damaged = masked[:-1] + bytes([masked[-1] ^ 1])
    for check in (lambda: recover(damaged, package, PASSWORD), lambda: recover_carrier(compact, "wrong-check-password")):
        try:
            check()
        except ValueError:
            continue
        raise AssertionError("Recovery accepted altered data or a wrong password")
    for blocks, decay in ((128, 5), (8000, 5)):
        diagnostic, _ = seal_fixture(wav, first, blocks, decay, PASSWORD, allow_overflow=True)
        assert unseal_fixture(diagnostic, PASSWORD) == wav
    return True


def _validate_recognition(evaluation, directory, manifest_name):
    source = evaluation / directory
    locations = _csv(source / "locations.csv")
    evaluations = _csv(source / "cases.csv")
    summary = _json(source / "summary.json")
    manifest_path = evaluation / manifest_name / "manifest.json"
    ids = {case["id"] for case in _json(manifest_path)["cases"]}
    assert summary["manifest_sha256"] == sha256(manifest_path.read_bytes()).hexdigest()
    assert set(row["id"] for row in locations) == ids and len(locations) == len(ids)
    located = [row for row in locations if row["status"] == "located"]
    assert summary["byte_exact_mute_and_pad_recoveries"] == len(located)
    assert all(row["mute_and_pad_recovery_exact"] == "True" for row in located)
    assert len(evaluations) == 4 * len(ids) + 8 * len(located)
    for name, group in summary["recognizers"].items():
        for condition, aggregate in group["conditions_on_located_subset"].items():
            rows = [row for row in evaluations if row["condition"] == condition and row["recognizer"] == name
                    and row["mfa_status"] == "located"]
            assert len(rows) == aggregate["samples"]
            assert sum(row["full_phrase_hit"] == "True" for row in rows) == aggregate["full_phrase_hits_all"]
            assert sum(int(row["public_edits"]) for row in rows) == aggregate["public_word_edits"]
    return {"utterances": len(ids), "located_and_exact_recovery": len(located), "transcripts": len(evaluations)}


def _recorded_diagnostic(evaluation):
    results = evaluation / "signal_recovery"
    rows = _csv(results / "cases.csv")
    counts = Counter((row["case"], row["status"]) for row in rows)
    for name, condition in _json(results / "summary.json")["conditions"].items():
        assert counts[name, "exact_same_size_pcm"] == condition["exact_same_size_wavs"]
        assert counts[name, "exact_riff_overflow"] == condition["exact_with_riff_overflow"]
    assert all(row["original_sha256"] == row["recovered_sha256"] for row in rows if row["status"].startswith("exact_"))
    return len(rows)


def _validate_reference_free(evaluation, directory):
    path = evaluation / directory
    rows = _csv(path / "cases.csv")
    summary = _json(path / "summary.json")
    located = [row for row in rows if row["status"] == "located"]
    withheld = [row for row in rows if row["status"] != "located"]
    assert len(rows) == summary["samples"]
    assert len(located) == summary["located_and_protected"] == summary["byte_exact_recoveries"]
    assert len(withheld) == summary["withheld_on_no_unique_match"]
    assert all(row["byte_exact_recovery"] == "True" and row["start_s"] and row["end_s"] for row in located)
    assert all(not row["protected_vosk_transcript"] and not row["byte_exact_recovery"] for row in withheld)
    assert sum(row["locator_source"] == "vosk" for row in rows) == summary["added_locations_from_vosk"]
    return {"protected": len(located), "withheld": len(withheld)}


def _validate_text(evaluation):
    path = evaluation / "text_candidates"
    rows = _csv(path / "cases.csv")
    summary = _json(path / "summary.json")
    for cohort, modes in summary["cohorts"].items():
        for mode, numbers in modes.items():
            group = [row for row in rows if (row["cohort"], row["mode"]) == (cohort, mode)]
            assert len(group) == numbers["cases"]
            accepted = []
            for row in group:
                phrases = json.loads(row["accepted_candidates"])
                target = set(row["reference_target_for_scoring"].split())
                assert len(phrases) == len(set(phrases)) == int(row["distinct_accepted_candidates"])
                assert all(target.isdisjoint(phrase.split()) for phrase in phrases)
                accepted.extend(phrases)
            assert len(set(accepted)) == numbers["unique_accepted_candidates"]
            assert sum(row["json_array_of_three_strings"] == "True" for row in group) == numbers["valid_json_arrays"]
    return len(rows)


def _validate_quality(evaluation, directory):
    path = evaluation / directory
    rows = _csv(path / "cases.csv")
    summary = _json(path / "summary.json")
    assert all(isfinite(float(row[name])) for row in rows for name in ("stoi", "pesq_wb"))
    for condition, total in summary["conditions"].items():
        group = [row for row in rows if row["condition"] == condition]
        assert len(group) == total["samples"]
        assert sum(row["wav_identical"] == "True" for row in group) == total["byte_identical_wav"]
    return len(rows)


def _validate_padding(evaluation):
    path = evaluation / "auto_padding"
    rows = _csv(path / "cases.csv")
    summary = _json(path / "summary.json")["cohorts"]["combined"]
    for margin, total in summary.items():
        group = [row for row in rows if row["margin_ms_per_side"] == margin]
        assert len(group) == total["samples"]
        assert sum(row["any_target_word"] == "True" for row in group) == total["samples_with_any_target_word"]
        assert sum(row["byte_exact_recovery"] == "True" for row in group) == total["byte_exact_recoveries"]
        assert sum(int(row["public_edits"]) for row in group) == total["public_edits"]
    return len(rows)


def _validate_metric_controls(evaluation):
    fixtures = evaluation / "target_metric_fixtures"
    cases = _json(fixtures / "manifest.json")["cases"]
    targets = {case["id"]: case["target"] for case in cases}
    assert len(targets) == len(cases) == 8
    for case in cases:
        wav = (fixtures / case["spoken_wav"]).read_bytes()
        assert sha256(wav).hexdigest() == case["sha256"]
        audio = decode_wav(wav)
        assert (audio.rate, audio.channels) == (RATE, 1)

    results = evaluation / "target_metric_controls"
    rows = _csv(results / "cases.csv")
    summary = _json(results / "summary.json")
    recognizers = ("whisper", "vosk")
    expected = {(case_id, model, condition) for case_id in targets for model in recognizers for condition in CONDITIONS}
    recorded = {(row["id"], row["recognizer"], row["condition"]) for row in rows}
    assert len(rows) == len(expected) and recorded == expected
    assert summary["controls"] == summary["exact_recovery_checks"] == len(targets)
    assert summary["scoring_unit_checks"] == _scoring_checks()
    for row in rows:
        assert row["target"] == targets[row["id"]]
        measures = _measure(tokens(row["target"]), tokens(row["target_sentence_reference"]),
                            row["utterance_transcript"], row["segment_transcript"])
        assert all(row[key] == str(value) for key, value in measures.items()), row["id"]
    for model in recognizers:
        for condition in CONDITIONS:
            group = [row for row in rows if (row["recognizer"], row["condition"]) == (model, condition)]
            hits = sum(row["target_phrase_hit"] == "True" for row in group)
            total = summary["recognizers"][model][condition]
            assert total["samples"] == len(group) and total["target_phrase_hits"] == hits
            assert isclose(total["tsr_control"], hits / len(group))
            for prefix, key in (("target_span", "twer_span_control"), ("target_sentence", "target_sentence_wer")):
                edits = sum(int(row[f"{prefix}_edits"]) for row in group)
                words = sum(int(row[f"{prefix}_words"]) for row in group)
                assert isclose(total[key], edits / words)
    return len(rows)


def _validate_block_sampling(evaluation):
    results = evaluation / "block_sampling"
    rows = _csv(results / "cases.csv")
    summary = _json(results / "summary.json")
    signals = ("low_tone_200hz", "high_tone_4000hz", "mixed_tones", "alternating_pcm")
    groups = {(signal, str(size)) for signal in signals for size in range(1, 6)}
    assert len(rows) == len(groups) == summary["cases"]
    assert {(row["fixed_signal"], row["block_size"]) for row in rows} == groups
    assert all(summary["checks"].values())
    for row in rows:
        assert int(row["count_before"]) == summary["frames"] == int(row["count_after"]) * int(row["block_size"])
        assert isclose(float(row["relative_l2_after_block_repeat"]) ** 2 + float(row["fraction_energy_retained"]), 1)
    mixed = next(row for row in rows if (row["fixed_signal"], row["block_size"]) == ("mixed_tones", "2"))
    assert all(mixed[key] == str(value) for key, value in summary["mixed_tone_s2"].items())
    return len(rows)


def _validate_transport(evaluation):
    results = evaluation / "transport_recovery"
    rows = _csv(results / "cases.csv")
    summary = _json(results / "summary.json")["transports"]
    assert len({(row["id"], row["transport"]) for row in rows}) == len(rows)
    assert {row["transport"] for row in rows} == summary.keys()
    for transport, counts in summary.items():
        group = [row for row in rows if row["transport"] == transport]
        assert counts["samples"] == len(group)
        for key in counts.keys() - {"samples"}:
            assert all(row[key] in ("True", "False") for row in group)
            assert counts[key] == sum(row[key] == "True" for row in group)
    return len(rows)


def _validate_reversible_attenuation(evaluation):
    manifest = evaluation / "multispan_alignment" / "manifest.json"
    results = evaluation / "reversible_attenuation"
    summary = _json(results / "summary.json")
    cases = {case["id"]: case for case in _json(manifest)["cases"]}
    assert len(cases) == summary["utterances"] == 48
    assert summary["two_interval_utterances"] == sum(len(case["spans"]) == 2 for case in cases.values())
    assert summary["manifest_sha256"] == sha256(manifest.read_bytes()).hexdigest()
    assert summary["recovery_checks"] == attenuation_regressions()

    recovery = _csv(results / "recovery.csv")
    records = {(row["id"], row["condition"]) for row in recovery}
    expected = {(case, condition) for case in cases for condition in ATTENUATION_CONDITIONS if condition != "original"}
    assert len(recovery) == len(expected) and records == expected
    for row in recovery:
        case = cases[row["id"]]
        source = (evaluation / case["cohort"] / f"{case['id']}.wav").read_bytes()
        assert row["cohort"] == case["cohort"]
        assert row["recovered_sha256"] == row["original_sha256"] == case["source_sha256"] == sha256(source).hexdigest()
        assert row["exact_recovery"] == "True"
        row["exact_recovery"] = True
        for field in ("intervals", "original_bytes", "public_bytes", "carrier_bytes", "full_wav_package_bytes",
                      "package_bytes", "pcm_capacity_bytes", "carrier_peak_added_counts", "covered_samples"):
            row[field] = int(row[field])
        assert row["intervals"] == len(case["spans"]) and row["original_bytes"] == len(source)
        assert row["covered_samples"] == sum(span["last"] - span["first"] for span in case["spans"])
        assert 0 <= row["carrier_peak_added_counts"] <= 128
        if row["carrier_mode"] == "pcm":
            assert row["package_bytes"] <= row["pcm_capacity_bytes"] and row["carrier_bytes"] == row["public_bytes"]
        else:
            assert row["carrier_mode"] == "riff" and row["package_bytes"] > row["pcm_capacity_bytes"]
            assert row["carrier_bytes"] - row["public_bytes"] == 8 + row["package_bytes"] + row["package_bytes"] % 2

    recognition = _csv(results / "recognition.csv")
    models = ("whisper", "vosk")
    groups = {(row["id"], row["condition"], row["recognizer"]) for row in recognition}
    expected = {(case, condition, model) for case in cases for condition in ATTENUATION_CONDITIONS for model in models}
    assert len(recognition) == len(expected) and groups == expected
    scored = [score_attenuation(cases[row["id"]], row["recognizer"], row["condition"], row["transcript"]) for row in recognition]
    for actual, recalculated in zip(recognition, scored, strict=True):
        assert all(actual[field] == str(value) for field, value in recalculated.items())
    totals = summarize_attenuation(recovery, scored)
    assert all(summary[key] == value for key, value in totals.items())
    return {"recovery_rows": len(recovery), "asr_rows": len(recognition), "two_intervals": summary["two_interval_utterances"]}


def _validate_automatic(evaluation):
    path = evaluation / "automatic_privacy"
    summary, rows = audit_privacy(evaluation)
    assert summary == _json(path / "summary.json")
    saved = _csv(path / "audit.csv")
    assert len(saved) == len(rows)
    for actual, computed in zip(saved, rows, strict=True):
        assert actual == {key: str(value) for key, value in computed.items()}
    return {key: summary[key] for key in ("attempted", "both_located", "withheld", "verified_carriers")}


def _validate_keyword_inputs(evaluation):
    path = evaluation / "keyword_inputs"
    rows = _csv(path / "cases.csv")
    summary = _json(path / "summary.json")
    assert summary["model_sha256"] == _json(evaluation / "keybert_results" / "summary.json")["model_sha256"]
    references = {}
    for cohort in ("heldout", "heldout_other"):
        for case in _json(evaluation / cohort / "manifest.json")["cases"]:
            references[case["id"], "reference"] = case["reference"]
        for row in _csv(evaluation / (cohort + "_results") / "cases.csv"):
            if row["condition"] == "clean":
                references[row["id"], row["recognizer"]] = row["transcript"]
    assert len(references) == len(rows) == 144
    for row in rows:
        text = references.pop((row["id"], row["source"]))
        assert row["transcript"] == text
        suggestions = json.loads(row["suggestions"])
        target = tokens(row["phrase"])
        assert row["present"] == str(contains_phrase(tokens(text), target))
        assert len(suggestions) <= 5 and all(contains_phrase(tokens(text), tokens(item)) for item in suggestions)
        rank = next((str(i) for i, phrase in enumerate(suggestions, 1) if tokens(phrase) == target), "")
        assert rank == row["rank"]
    for name, totals in summary["sources"].items():
        group = [row for row in rows if row["source"] == name]
        assert totals == {"utterances": len(group), "present": sum(row["present"] == "True" for row in group),
                          "top1": sum(row["rank"] == "1" for row in group),
                          "top5": sum(bool(row["rank"]) for row in group)}
    return len(rows)


def _validate_aliases(evaluation, directory):
    import numpy as np
    from check_alias_capacity import measure as capacity
    from evaluate_spoken_aliases import DEMO_PASSWORD, aggregate, digest, measure, verify_audio
    from spoken_alias import restore, unpack

    folder = evaluation / "spoken_aliases"
    results = evaluation / directory
    if directory == "alias_compact":
        assert capacity(evaluation) == _json(folder / "capacity.json")
    summary = _json(results / "summary.json")
    cases = _json(evaluation / "corpus/manifest.json")["cases"]
    plan = _json(folder / "plan.json")
    assert len({item["alias"] for item in plan}) == len(plan) == 8
    used = set()
    for case, item, info in zip(cases, plan, summary["files"], strict=True):
        key = item["id"]
        assert case["id"] == info["id"] == key and item["keyword"] == case["phrase"]
        assert item["alias"] == next(name for name in item["candidates"] if name not in used)
        used.add(item["alias"])
        assert tokens(item["context"].replace("[MASK]", item["keyword"])) == tokens(case["reference"])
        original = (evaluation / "corpus" / case["file"]).read_bytes()
        carrier = (results / (key + ".wav")).read_bytes()
        assert digest((folder / (key + ".wav")).read_bytes()) == info["spoken_sha256"]
        assert digest(carrier) == info["carrier_sha256"]
        assert digest(verify_audio(original, carrier, info)) == info["restored_sha256"] == case["sha256"]
        if directory == "alias_compact":
            clean, _ = unpack(carrier)
            baseline, _ = unpack((evaluation / "alias_results" / (key + ".wav")).read_bytes())
            assert clean == baseline and len(carrier) == len(clean) and info["extra_bytes"] == 0
            pcm = np.frombuffer(decode_wav(clean).pcm, dtype="<i2").astype(np.float64)
            delta = np.frombuffer(decode_wav(carrier).pcm, dtype="<i2") - pcm
            assert np.max(np.abs(delta)) == info["peak_change"] <= 32
            assert isclose(info["embedding_snr_db"], 20 * np.log10(np.linalg.norm(pcm) / np.linalg.norm(delta)))
    for data, password in ((carrier, "invalid-demo-password"), (carrier[:-1], DEMO_PASSWORD),
                           (carrier[:100] + bytes([carrier[100] ^ 1]) + carrier[101:], DEMO_PASSWORD)):
        try:
            restore(data, password)
        except ValueError:
            continue
        raise AssertionError("An invalid alias carrier was accepted")
    entries = {item["id"]: item for item in plan}
    rows = _csv(results / "cases.csv")
    expected = {(key, model, condition) for key in entries for model in ("whisper", "vosk")
                for condition in ("original", "replaced", "restored")}
    assert len(rows) == len(expected) and {(r["id"], r["model"], r["condition"]) for r in rows} == expected
    for row in rows:
        measures = measure(entries[row["id"]], row["transcript"])
        assert all(row[key] == str(value) for key, value in measures.items())
        row.update(measures)
    assert aggregate(rows) == summary["recognition"]
    return {"restored": len(entries), "transcripts": len(rows)}


def _author_samples(evaluation, include_audio=True):
    import numpy as np
    from evaluate_author_samples import score, summarize
    from reversible_attenuation import Interval, make_carrier, protect_intervals, recover_carrier as restore_control

    path = evaluation / "author_samples"
    cases = {case["id"]: case for case in _json(path / "manifest.json")["cases"]}
    assert len(cases) == 3
    for name in ("results", "local_control"):
        folder = path / name
        summary = _json(folder / "summary.json")
        rows = _csv(folder / "recognition.csv")
        expected = {(key, model, condition) for key in cases for model in ("whisper", "vosk", "wav2vec2")
                    for condition in ("clean", "protected", "recovered")}
        assert len(rows) == len(expected)
        for row in rows:
            row["id"] = int(row["id"])
            expected.remove((row["id"], row["model"], row["condition"]))
            metrics = score(cases[row["id"]], row["text"])
            assert all(row[key] == str(value) for key, value in metrics.items())
            row.update(metrics)
        quality = _csv(folder / "quality.csv")
        assert len(quality) == 6
        for row in quality:
            key = int(row["id"])
            if include_audio:
                files = cases[key]["files"]
                clips = {stage: (path / "audio" / item["name"]).read_bytes() for stage, item in files.items()}
                assert all(sha256(wav).hexdigest() == files[stage]["sha256"] for stage, wav in clips.items())
                if name == "local_control":
                    control = summary["controls"][key - 1]
                    assert control["id"] == key and control["exact"]
                    interval = Interval(control["start_frame"], control["end_frame"], 0)
                    carrier, mode, _ = make_carrier(*protect_intervals(clips["clean"], [interval], PASSWORD))
                    assert mode == control["storage"]
                    clips["protected"] = carrier
                    clips["recovered"] = restore_control(carrier, PASSWORD)
                    assert clips["recovered"] == clips["clean"]
                original = np.frombuffer(decode_wav(clips["clean"]).pcm, dtype="<i2").astype(float)
                candidate = np.frombuffer(decode_wav(clips[row["condition"]]).pcm, dtype="<i2").astype(float)
                error = original - candidate
                assert len(error) == int(row["frames"]) and np.count_nonzero(error) == int(row["changed_samples"])
                assert np.max(np.abs(error)) == int(row["max_pcm_error"])
            for field in ("snr_db", "si_sdr_db", "stoi", "pesq_wb"):
                row[field] = float(row[field]) if row[field] else None
            if include_audio and error.any():
                assert isclose(row["snr_db"], 20 * np.log10(np.linalg.norm(original) / np.linalg.norm(error)))
        computed = summarize(rows, quality)
        for field in ("quality", "models"):
            assert computed[field] == summary[field]
    return {"author_wavs_checked": 9 if include_audio else 0, "recognition_rows": 54, "quality_rows": 12}


def verify(root):
    from verify_real_speech import verify as verify_real

    evaluation = root / "evaluation"
    checks = {"fixture_files": _fixtures(evaluation), "audio_round_trip": _audio_round_trip(root),
              "test_clean": _validate_recognition(evaluation, "heldout_results", "heldout"),
              "test_other": _validate_recognition(evaluation, "heldout_other_results", "heldout_other"),
              "signal_trials_checked": _recorded_diagnostic(evaluation),
              "reference_free_clean": _validate_reference_free(evaluation, "reference_free_fallback"),
              "reference_free_other": _validate_reference_free(evaluation, "reference_free_other"),
              "text_trials_checked": _validate_text(evaluation),
              "quality_rows_checked": sum(_validate_quality(evaluation, name) for name in ("audio_quality", "audio_quality_other")),
              "automatic_padding_rows_checked": _validate_padding(evaluation),
              "target_metric_rows_checked": _validate_metric_controls(evaluation),
              "block_sampling_rows_checked": _validate_block_sampling(evaluation),
              "transport_recovery_rows_checked": _validate_transport(evaluation),
              "reversible_attenuation": _validate_reversible_attenuation(evaluation),
              "multispan_quality_rows_checked": _validate_quality(evaluation, "multispan_quality"),
              "automatic_multi_phrase": _validate_automatic(evaluation),
              "keyword_input_rows": _validate_keyword_inputs(evaluation),
              "spoken_aliases": _validate_aliases(evaluation, "alias_results"),
              "compact_aliases": _validate_aliases(evaluation, "alias_compact"),
              "author_samples": _author_samples(evaluation, include_audio=(evaluation / 'author_samples' / 'audio').is_dir()),
              "real_speech": verify_real(evaluation)}
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    verify(parser.parse_args().root)
