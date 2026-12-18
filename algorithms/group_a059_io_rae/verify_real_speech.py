"""Replay recorded carriers and independently recount matched phrases and word errors."""

from collections import Counter
import csv
from hashlib import sha256
from math import isclose
from statistics import median

import numpy as np

from audio_privacy import decode_wav, interval_frames
from bounded_alias_recovery import MAX_BITS, _pack_predictive, _unpack_predictive, restore_alias
from evaluate_asr import tokens, word_edits
from evaluate_bounded_alias import check_samples
from evaluate_real_aliases import CONDITIONS, DATA, DEMO_PASSWORD, MODELS, read, score, summarize
from evaluate_spoken_aliases import verify_audio
from spoken_alias import _spoken_samples, unpack


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def verify_bounds(root, plans, folder):
    results = root / folder
    table = rows(results / "cases.csv")
    summary = read(results / "summary.json")
    assert len(table) == len(plans) == summary["attempted"]
    successes = [row for row in table if row["fits"] == "True"]
    assert len(successes) == summary["fixed_size"]
    assert summary["widths"] == dict(Counter(row["bits_required"] for row in table))
    assert len({row["id"] for row in table}) == len(table)
    for row in table:
        key = row["id"]
        item = plans[key]
        name = key + ".wav"
        width = int(row["bits_required"])
        assert (width <= MAX_BITS) == (row["fits"] == "True")
        if width > MAX_BITS:
            assert not (results / name).exists()
            continue
        source = (root / item["cohort"] / name).read_bytes()
        carrier = (results / name).read_bytes()
        assert sha256(carrier).hexdigest() == row["carrier_sha256"]
        assert len(carrier) == int(row["public_bytes"])
        restored = restore_alias(carrier, DEMO_PASSWORD)
        first, last = interval_frames(decode_wav(source), item["start"], item["end"])
        assert (first, last) == (int(row["first"]), int(row["last"]))
        assert check_samples(source, restored, first, last, width) == int(row["peak_error"])
        a = np.frombuffer(decode_wav(source).pcm, dtype="<i2").astype(float)
        b = np.frombuffer(decode_wav(restored).pcm, dtype="<i2").astype(float)
        assert isclose(float(row["recovery_snr"]), 20 * np.log10(np.linalg.norm(a) / np.linalg.norm(a - b)))
    for key, value in summary["quality_medians"].items():
        assert isclose(median(float(row[key]) for row in successes), value)
    return len(successes)


def verify(root=DATA):
    plan = read(root / "real_ranked/plan.json")
    plans = {item["id"]: item for item in plan}
    withheld = read(root / "real_ranked/withheld.json")
    cases = {case["id"]: case for cohort in ("heldout", "heldout_other")
             for case in read(root / cohort / "manifest.json")["cases"]}
    assert len(plans) == len(plan) == len(cases) == 48 and not withheld
    result = root / "real_results"
    files = read(result / "files.json")
    file_index = {(row["id"], row["condition"]): row for row in files}
    assert len(file_index) == len(files) == 4 * len(plan)
    for key, item in plans.items():
        name = key + ".wav"
        case = cases[key]
        assert tokens(item["context"].replace("[MASK]", item["keyword"])) == tokens(case["reference"])
        assert item["initial_alias"] == item["generation"]["accepted_candidates"][0]
        assert item["alias"] == max(item["similarity"], key=item["similarity"].get)
        assert set(tokens(item["keyword"])).isdisjoint(tokens(item["alias"]))
        source = (root / item["cohort"] / name).read_bytes()
        assert sha256(source).hexdigest() == item["sha256"] == case["sha256"]
        for condition in CONDITIONS[1:]:
            assert file_index[key, condition]["restored_sha256"] == item["sha256"]
        info = file_index[key, "spoken"]
        carrier = (result / name).read_bytes()
        assert sha256(carrier).hexdigest() == info["carrier_sha256"]
        verify_audio(source, carrier, info)
        public, _ = unpack(carrier)
        pcm = decode_wav(public).pcm
        recording = decode_wav((root / "real_ranked" / name).read_bytes())
        begin = 2 * info["first"]
        assert pcm[begin:begin + 2 * info["alias_frames"]] == _spoken_samples(recording).tobytes()
    table = rows(result / "recognition.csv")
    expected = {(key, model, condition) for key in plans for model in MODELS for condition in CONDITIONS}
    for row in table:
        expected.remove((row["id"], row["model"], row["condition"]))
        values = score(plans[row["id"]], row["transcript"], row["condition"])
        assert all(row[field] == str(value) for field, value in values.items())
        row.update(values)
    assert not expected and summarize(plan, withheld, table, files) == read(result / "summary.json")
    counts = {folder: verify_bounds(root, plans, folder) for folder in ("real_bounded", "real_predictive")}
    recognition = rows(root / "real_predictive/asr.csv")
    assert len(recognition) == len(plan) and {row["id"] for row in recognition} == plans.keys()
    for row in recognition:
        ref = tokens(cases[row["id"]]["reference"])
        assert int(row["original_edits"]) == word_edits(ref, tokens(row["clean"]))
        assert int(row["restored_edits"]) == word_edits(ref, tokens(row["restored"]))
        assert row["transcript_equal"] == str(tokens(row["clean"]) == tokens(row["restored"]))
        assert all(row[k] == str(v) for k, v in score(plans[row["id"]], row["carrier"], "spoken").items())
    edge = np.arange(-32768, 32768, dtype="<i2")
    np.random.default_rng(1217).shuffle(edge)
    assert _unpack_predictive(_pack_predictive(edge), len(edge)) == edge.tobytes()
    example = (root / "real_predictive" / (plan[0]["id"] + ".wav")).read_bytes()
    for data, password in ((example, "incorrect-password"), (example[:-2], DEMO_PASSWORD),
                           (example[:-1] + bytes([example[-1] ^ 1]), DEMO_PASSWORD)):
        try:
            restore_alias(data, password)
        except ValueError:
            continue
        raise AssertionError("Bad carrier accepted")
    return {"verified_exact": len(plan), "transcripts": len(table), "bounded_carriers": counts,
            "bounded_asr_cases": len(recognition)}


if __name__ == "__main__":
    print(verify())
