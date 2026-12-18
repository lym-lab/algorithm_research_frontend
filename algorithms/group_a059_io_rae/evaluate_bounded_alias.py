"""Measure storage, recovery and speech quality for fixed-size and exact carriers."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

import numpy as np

from audio_privacy import decode_wav, interval_frames
from bounded_alias_recovery import MAX_BITS, restore_alias, seal_alias
from evaluate_spoken_aliases import DATA, DEMO_PASSWORD, verify_audio
from spoken_alias import replace, unpack


def check_samples(original, restored, first, last, width):
    source = np.frombuffer(decode_wav(original).pcm, dtype="<i2").astype(np.int32)
    output = np.frombuffer(decode_wav(restored).pcm, dtype="<i2")
    assert len(source) == len(output)
    error = source - output
    assert not error[first:last].any()
    peak = int(np.max(np.abs(error)))
    assert peak <= (1 << (width - 1))
    return peak


def measures(reference, candidate):
    from evaluate_audio_quality import floats, _signal_metrics
    from pesq import pesq
    from pystoi import stoi

    a, b = floats(reference), floats(candidate)
    metrics = _signal_metrics(a, b)
    return {"snr": metrics["snr_db"], "si_sdr": metrics["si_sdr_db"],
            "stoi": float(stoi(a, b, 16000)), "pesq": float(pesq(16000, a, b, "wb"))}


def evaluate(inputs, output, predictive=True):
    output.mkdir(parents=True, exist_ok=False)
    plan = json.loads((inputs / "plan.json").read_text(encoding="utf-8"))
    rows = []
    for item in plan:
        name = item["id"] + ".wav"
        original = (DATA / item["cohort"] / name).read_bytes()
        assert sha256(original).hexdigest() == item["sha256"]
        spoken = (inputs / name).read_bytes()
        first, last = interval_frames(decode_wav(original), item["start"], item["end"])
        exact, info = replace(original, spoken, item["start"], item["end"], DEMO_PASSWORD)
        verify_audio(original, exact, info)
        public, _ = unpack(exact)
        bounded, width = seal_alias(original, spoken, first, last, DEMO_PASSWORD, predictive=predictive)
        row = {"id": item["id"], "cohort": item["cohort"], "first": first, "last": last,
               "public_bytes": len(public), "exact_extra_bytes": len(exact) - len(public),
               "bits_required": width, "fits": bounded is not None}
        if bounded is not None:
            assert len(bounded) == len(public)
            restored = restore_alias(bounded, DEMO_PASSWORD)
            peak = check_samples(original, restored, first, last, width)
            row.update(peak_error=peak, private_exact=True, carrier_sha256=sha256(bounded).hexdigest())
            for key, ref, test in (("recovery", original, restored), ("embedding", public, bounded)):
                row.update({key + "_" + name: number for name, number in measures(ref, test).items()})
            (output / name).write_bytes(bounded)
        rows.append(row)
        print(item["id"], width, flush=True)
    with (output / "cases.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    ok = [row for row in rows if row["fits"]]
    summary = {"attempted": len(rows), "fixed_size": len(ok), "overflow": len(rows) - len(ok),
               "max_bits": MAX_BITS, "widths": dict(Counter(row["bits_required"] for row in rows)),
               "median_exact_overhead_on_fitting_subset": median(r["exact_extra_bytes"] for r in ok) if ok else None,
               "quality_medians": {}, "reference": "embedding vs audible edit, recovery vs original recording"}
    if ok:
        for field in ok[0]:
            if field.startswith(("recovery_", "embedding_")) or field == "peak_error":
                summary["quality_medians"][field] = median(row[field] for row in ok)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=DATA / "real_ranked")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", action="store_true", help="Use only raw PCM with zlib compression")
    args = parser.parse_args()
    evaluate(args.inputs, args.output, not args.baseline)
