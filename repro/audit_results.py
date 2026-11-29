"""Verify the published-weight experiments from raw bits and archive the underlying records."""

import argparse
import csv
import hashlib
import json
import sqlite3
import tempfile
import zipfile
from contextlib import closing
from pathlib import Path

import numpy as np
import soundfile as sf

from report import METHODS


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verify_method(full, method, key, samples, protocol):
    conditions = ["Identity", *protocol["reconstruction"], *protocol["traditional"]]
    bits = 10 if method == "TimbreWM" else 16
    popcount = np.array([n.bit_count() for n in range(1 << bits)], dtype=np.uint8)
    lookup = {}
    metrics = {}
    bit_count = 0
    with closing(sqlite3.connect(f"{(full / (key + '.sqlite')).resolve().as_uri()}?mode=ro", uri=True)) as db:
        check(db.execute("PRAGMA integrity_check").fetchall() == [("ok",)], key)
        scope = json.loads(db.execute("SELECT value FROM metadata WHERE key='scope'").fetchone()[0])
        check(scope["samples"] == samples and scope["protocol"] == protocol, f"{key} evaluation scope")
        check(scope["method"] == method and scope["checkpoint"] == "published", f"{key} weights")
        check({c for c, in db.execute("SELECT DISTINCT distortion FROM predictions")} == set(conditions), key)
        for name in conditions:
            rows = db.execute(
                "SELECT sample, nbits, payload, decoded, bits_correct, far_error FROM predictions "
                "WHERE distortion=? ORDER BY sample", (name,),
            ).fetchall()
            check([r[0] for r in rows] == samples, f"{key}/{name} sample identity")
            check(all(r[1] == bits and len(r[2]) == bits and len(r[3]) == bits for r in rows), f"{key} bit width")
            true = np.array([int(r[2], 2) for r in rows], dtype=np.uint32)
            decoded = np.array([int(r[3], 2) for r in rows], dtype=np.uint32)
            check(len(np.unique(true)) == len(samples), f"{key} message collision")
            if lookup:
                check(lookup == dict(zip(samples, true.tolist())), f"{key}/{name} message consistency")
            else:
                lookup = dict(zip(samples, true.tolist()))
            distances = popcount[decoded[:, None] ^ true[None, :]]
            ground = distances.diagonal()
            nearest = distances.min(axis=1)
            ties = (distances == nearest[:, None]).sum(axis=1) > 1
            correct = bits - ground
            errors = (ground > nearest) | ties
            check(np.array_equal(correct, [r[4] for r in rows]), f"{key}/{name} ACC")
            check(np.array_equal(errors, [r[5] for r in rows]), f"{key}/{name} FAR")
            metrics[name] = (float(correct.mean() / bits), float(errors.mean()))
            bit_count += len(rows) * bits
        quality = db.execute("SELECT sample, pesq, stoi, si_snr FROM quality ORDER BY sample").fetchall()
        check([r[0] for r in quality] == samples, f"{key} quality coverage")
    check(np.isfinite([r[1:] for r in quality]).all(), f"{key} finite fidelity scores")
    files = {sample.replace("/", "__") + ".wav" for sample in samples}
    check(files == {f.name for f in (full / "audio" / key).glob("*.wav")}, f"{key} audio files")
    mos_path = full / "mos" / key
    nisqa, visqol = read_rows(mos_path / "NISQA_results.csv"), read_rows(mos_path / "visqol.csv")
    check(len(nisqa) == len(files) and {r["deg"] for r in nisqa} == files, f"{key} NISQA coverage")
    check(len(visqol) == len(samples) and {r["sample"] for r in visqol} == set(samples), f"{key} ViSQOL coverage")
    mean_nisqa = float(np.mean([float(row["mos_pred"]) for row in nisqa]))
    mean_visqol = float(np.mean([float(row["visqol"]) for row in visqol]))
    fidelity = dict(zip(("PESQ", "STOI", "SI-SNR"), np.mean([r[1:] for r in quality], axis=0)))
    return lookup, metrics, {"NISQA": mean_nisqa, **fidelity}, mean_visqol, bit_count


def verify_tables(tables, protocol, metrics, quality, visqol):
    verified = {}
    for section, number in [("reconstruction", "I"), ("traditional", "II")]:
        rows = read_rows(tables / f"Table_{number}.csv")
        names = list(protocol[section])
        check([r["Distortion"] for r in rows] == [*names, "Average"], f"Table {number} rows")
        for row in rows:
            condition = row["Distortion"]
            for method, results in metrics.items():
                pair = results[condition] if condition != "Average" else np.mean([results[n] for n in names], axis=0)
                for metric, value in zip(("ACC", "FAR"), pair):
                    check(row[f"{method} {metric}"] == f"{value:.2f}", f"Table {number} {condition} {method} {metric}")
        verified[number] = len(rows) * 2 * len(METHODS)
    rows = read_rows(tables / "Table_III.csv")
    check({r["Method"] for r in rows} == set(METHODS), "Table III methods")
    for row in rows:
        for metric, value in quality[row["Method"]].items():
            check(row[metric] == f"{value:.2f}", f"Table III {row['Method']} {metric}")
    verified["III"] = len(rows) * 4
    full, *missing = read_rows(tables / "Table_IV.csv")
    names = [*protocol["reconstruction"], *protocol["traditional"]]
    acc, far = np.mean([metrics["Ours"][n] for n in names], axis=0)
    for label, value in {"ACC": acc, "FAR": far, "PESQ": quality["Ours"]["PESQ"], "STOI": quality["Ours"]["STOI"]}.items():
        check(full[label] == f"{value:.2f}", "Table IV published-weight control")
    verified["IV_published_weight"] = 4
    for row in read_rows(tables / "Figure_4_scores.csv"):
        check(row["ViSQOL MOS"] == f"{visqol[row['Method']]:.2f}", "Fig. 4 mean")
    return verified


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    project = args.project.resolve()
    full = project / "outputs" / "full"
    tables = project / "outputs" / "tables"
    protocol_path = project / "repro" / "protocol.json"
    protocol = json.loads(protocol_path.read_text())
    manifests = sorted((project / "datasets" / "eval").glob("*/manifest.json"))
    corpus = {p.parent.name: json.loads(p.read_text()) for p in manifests}
    check(len(corpus) == 3 and all(len(rows) == 200 for rows in corpus.values()), "Corpora")
    samples = sorted(r["id"] for group in corpus.values() for r in group)
    check(len(set(samples)) == 600, "Unique source IDs")
    seconds = {name: sum(info.frames / info.samplerate for r in group for info in [sf.info(r["path"])])
               for name, group in corpus.items()}
    metrics, quality, visqol, messages = {}, {}, {}, {}
    bits = 0
    for method, key in METHODS.items():
        watermarks, metrics[method], quality[method], visqol[method], method_bits = verify_method(
            full, method, key, samples, protocol,
        )
        if method != "TimbreWM":
            check(not messages or messages == watermarks, f"{method} cross-method messages")
            messages = watermarks
        bits += method_bits
    cells = verify_tables(tables, protocol, metrics, quality, visqol)
    args.out.mkdir(parents=True, exist_ok=True)
    packed = args.out / "per_sample_results.zip"
    with tempfile.TemporaryDirectory(dir=args.out) as staging:
        tmp = Path(staging)
        with zipfile.ZipFile(tmp / packed.name, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for key in METHODS.values():
                file = full / f"{key}.sqlite"
                with closing(sqlite3.connect(f"{file.as_uri()}?mode=ro", uri=True)) as src, closing(sqlite3.connect(tmp / file.name)) as dst:
                    src.backup(dst)
                archive.write(tmp / file.name, "predictions/" + file.name)
                for filename in ("NISQA_results.csv", "visqol.csv"):
                    archive.write(full / "mos" / key / filename, f"quality/{key}/{filename}")
            for p in manifests:
                archive.write(p, f"manifests/{p.parent.name}.json")
            archive.write(protocol_path, "protocol.json")
        (tmp / packed.name).replace(packed)
    summary = {"samples_per_corpus": {k: len(v) for k, v in corpus.items()}, "duration_seconds": seconds,
               "prediction_rows": len(METHODS) * len(samples) * len(metrics["Ours"]),
               "decoded_bits_checked": bits, "verified_table_cells": cells, "quality_samples_per_method": len(samples),
               "mean_quality": quality, "mean_visqol": visqol, "case_study_sample": samples[0],
               "archive_sha256": hashlib.sha256(packed.read_bytes()).hexdigest()}
    (args.out / "verification.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: summary[k] for k in ("prediction_rows", "decoded_bits_checked", "verified_table_cells")}))


if __name__ == "__main__":
    main()
