"""Create a fixed matched cohort and report paired measurements without pooling speakers."""
from __future__ import annotations

import argparse
import csv
from file_hash import file_digest
from itertools import zip_longest
import json
from pathlib import Path
import re
from statistics import mean

from experiments.summarize import cluster_interval, describe

KEYS = ("official_subset","speaker_id","sample","selection_seed","condition","attack_seed",
        "attack_parameters","crop_start_sample","expected_bits","trial","length_request_s","bits","crop_seed","payload_seed")


def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows, keys=None):
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=keys or list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def cohort(data, target):
    targets=[]
    for name in ("test-clean","test-other"):
        found={}
        src=data/"stage3"/name/"manifest.csv"
        for row in read(src):
            found.setdefault(row["speaker_id"],row)
        selected=[]
        for speaker in sorted(found,key=int)[:6]:
            row=found[speaker].copy()
            row["path"]=f"../../stage3/{name}/"+row["path"]
            selected.append(row)
        targets.append(selected)
    rows=[row for pair in zip_longest(*targets) for row in pair if row is not None]
    target.mkdir(parents=True,exist_ok=True)
    write(target/"manifest.csv",rows)
    for index in range(0,len(rows),2):
        write(target/f"shard{index//2+1:02}.csv",rows[index:index+2])


def metrics(group):
    row=describe(group,bootstrap=True)
    marked=group[0]["condition"]!="unmarked"
    permitted=[r for r in group if r["embedded"]=="1"]
    decoded=[r for r in group if r["decoded_bits"]]
    group_ci=cluster_interval(permitted,"complete_recovery") if permitted else (None,None)
    checks=[float(r["attack_ms"]) for r in group if r["attack_ms"]]
    wrong=sum(a!=b and b!="?" for r in decoded for a,b in zip(r["expected_bits"],r["decoded_bits"])) if marked else None
    denom=sum(len(r["decoded_bits"].replace("?", "")) for r in decoded) if marked else 0
    return {**row, "conditional_complete_recovery":row["complete_count"]/len(permitted) if marked and permitted else None,
            "conditional_ci95_low":group_ci[0],"conditional_ci95_high":group_ci[1],
            "formal_non_erasure_wrong_per_defined_output_bit":wrong/denom if denom else None,
            "distortion_ms":mean(checks) if checks else None}


def formal_run_identity(csv_path, mode, row_count):
    path = csv_path.with_suffix(".run.json")
    receipt = json.loads(path.read_text(encoding="utf-8"))
    config = receipt.get("config", {})
    meta = receipt.get("checkpoint_metadata", {})
    checkpoint_hash = receipt.get("checkpoint_sha256") or ""
    revision = receipt.get("model_revision") or ""
    manifests = receipt.get("input_manifest_sha256")
    if (receipt.get("status") != "complete" or receipt.get("rows") != row_count
            or config.get("backend") != "discretewm_lite" or config.get("position_mode") != mode
            or config.get("checkpoint_role") != "formal" or meta.get("format_version") != 1
            or meta.get("stage") != 2 or meta.get("manipulator_trained") is not True
            or type(meta.get("step")) is not int or meta["step"] <= 0
            or not re.fullmatch(r"[0-9a-f]{64}", checkpoint_hash)
            or not re.fullmatch(r"[0-9a-f]{40}", revision)
            or not manifests):
        raise ValueError(f"Incomplete or incompatible formal Stage 2 receipt: {path}")
    common_config = {key: value for key, value in config.items() if key != "position_mode"}
    return {"checkpoint_sha256": checkpoint_hash, "model_revision": revision, "checkpoint_metadata": meta,
            "input_manifest_sha256": manifests, "device_request": receipt.get("device_request"),
            "config": common_config}


def aggregate(baseline, shards, output, *, reference=None, lite_fixed=None, lite_localized=None,
              length=None, bits=None, conditions=(), exclude_conditions=(), allow_smoke=False,
              verify_formal_receipts=False, reference_sha256=None):
    if verify_formal_receipts and (allow_smoke or not (lite_fixed and lite_localized)):
        raise ValueError("Formal receipt verification requires both Lite modes and excludes smoke.")
    verified_reference = None
    if reference_sha256:
        if reference is None:
            raise ValueError("Reference SHA256 requires --reference-trials.")
        with reference.open("rb") as f:
            verified_reference = file_digest(f, "sha256").hexdigest()
        if verified_reference != reference_sha256.lower():
            raise ValueError("Historical trial CSV SHA256 mismatch.")
    if reference:
        reference_rows = read(reference)
        groups = {name: [r for r in reference_rows if r["backend"] == name]
                  for name in ("baseline", "wavmark")}
    else:
        groups = {"baseline": read(baseline)}
        if shards:
            groups["wavmark"] = [r for p in shards for r in read(p)]
    identity = None
    for mode, path in (("fixed", lite_fixed), ("localized", lite_localized)):
        if path:
            model_rows = read(path)
            roles = {"formal", "smoke"} if allow_smoke else {"formal"}
            if any(r["backend"] != "discretewm_lite" or r.get("position_mode") != mode
                   or r.get("checkpoint_role") not in roles for r in model_rows):
                raise ValueError(f"Unexpected Member A backend, position mode or checkpoint role: {path}")
            if len({r["checkpoint_role"] for r in model_rows}) != 1:
                raise ValueError(f"Member A file must use exactly one checkpoint role: {path}")
            if verify_formal_receipts:
                current = formal_run_identity(path, mode, len(model_rows))
                if identity is not None and identity != current:
                    raise ValueError("The two Lite modes have different formal run provenance.")
                identity = current
            groups[f"discretewm_lite_{mode}"] = model_rows
    lite_roles = {r["checkpoint_role"] for method, rows in groups.items()
                  if method.startswith("discretewm_lite") for r in rows}
    if len(lite_roles) > 1:
        raise ValueError("Paired model modes must share the same checkpoint role.")

    pairs = None
    for name, rows in groups.items():
        selected = [r for r in rows if (length is None or r["length_request_s"] == length)
                    and (bits is None or int(r["bits"]) == bits)
                    and (not conditions or r["condition"] in conditions) and r["condition"] not in exclude_conditions]
        keys = {tuple(row[k] for k in KEYS) for row in selected}
        if not keys or len(keys) != len(selected) or (pairs is not None and keys != pairs):
            raise ValueError(f"Trial keys are empty or not one-to-one for {name}.")
        pairs = keys
        groups[name] = selected

    combined = [dict(row, method=name) for name, rows in groups.items() for row in rows]
    fields = list(dict.fromkeys(key for row in combined for key in row))
    output.mkdir(parents=True, exist_ok=True)
    write(output/"matched_trials.csv", combined, fields)
    result = []
    for name, rows in groups.items():
        for duration, width in sorted({(r["length_request_s"], r["bits"]) for r in rows}):
            size_rows = [r for r in rows if (r["length_request_s"], r["bits"]) == (duration, width)]
            for designation in ("all", "test-clean", "test-other"):
                sub = [r for r in size_rows if designation == "all" or r["official_subset"] == designation]
                split_conditions = {condition: [r for r in sub if r["condition"] == condition]
                                    for condition in dict.fromkeys(r["condition"] for r in sub)}
                split_conditions["all_marked"] = [r for r in sub if r["condition"] != "unmarked"]
                for condition, entries in split_conditions.items():
                    if entries:
                        result.append(dict(backend=entries[0]["backend"], method=name, subset=designation,
                                           position_mode=entries[0].get("position_mode"),
                                           checkpoint_role=entries[0].get("checkpoint_role"),
                                           length_request_s=duration, bits=width,
                                           condition=condition, **metrics(entries)))
    write(output/"matched_summary.csv",result)
    (output/"matched_pairing.json").write_text(json.dumps({"paired":len(pairs),"algorithms":list(groups),
                "checkpoint_role": next(iter(lite_roles), None),
                "verified_formal_run": identity, "verified_reference_sha256": verified_reference,
                "speaker_counts":len({(r["official_subset"], r["speaker_id"]) for r in combined}),
                "length_request_s": length, "bits": bits, "conditions": list(conditions),
                "excluded_conditions": list(exclude_conditions),
                "key_fields":KEYS},indent=2)+"\n")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cohort",type=Path)
    p.add_argument("--data",type=Path)
    p.add_argument("--baseline",type=Path)
    p.add_argument("--wavmark",type=Path,nargs="+")
    p.add_argument("--reference-trials", type=Path)
    p.add_argument("--reference-sha256")
    p.add_argument("--verify-formal-receipts", action="store_true")
    p.add_argument("--lite-fixed", type=Path)
    p.add_argument("--lite-localized", type=Path)
    p.add_argument("--length-request")
    p.add_argument("--payload-bits", type=int)
    p.add_argument("--condition", action="append", default=[])
    p.add_argument("--exclude-condition", action="append", default=[])
    p.add_argument("--allow-smoke", action="store_true")
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    if a.cohort:
        cohort(a.data,a.cohort)
    else:
        if not a.out or not (a.reference_trials or (a.baseline and (a.wavmark or a.lite_fixed or a.lite_localized))):
            p.error("Supply --out and either --reference-trials or --baseline with at least one comparison.")
        if a.reference_trials and (a.baseline or a.wavmark):
            p.error("--reference-trials already supplies Baseline and WavMark.")
        aggregate(a.baseline, a.wavmark, a.out, reference=a.reference_trials, lite_fixed=a.lite_fixed,
                  lite_localized=a.lite_localized, length=a.length_request, bits=a.payload_bits,
                  conditions=a.condition, exclude_conditions=a.exclude_condition, allow_smoke=a.allow_smoke,
                  verify_formal_receipts=a.verify_formal_receipts, reference_sha256=a.reference_sha256)

if __name__=="__main__":
    main()
