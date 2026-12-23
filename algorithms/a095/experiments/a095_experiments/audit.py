"""Causal audit of the Seed-VC built-in anonymization baseline.

The audit tests stage usage, not just CFG equivalence:
- the AR stage must receive an empty external-target tensor;
- feeding different AR targets, changing cfg2, or changing projection mode
  must not change the raw float waveform;
- changing cfg1, feeding a different CFM target, or switching to the
  non-convert_style branch must change it.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from .paths import CORE_REPO, DATA_DIR, WORK_DIR
from .prepare_data import sha256_file

INFER_ENTRY = Path(__file__).with_name("infer_entry.py")


def _sample_rows(manifest: dict, count: int) -> list[dict]:
    selected = []
    for gender in ("M", "F"):
        rows = [s for s in manifest["samples"] if s["gender"] == gender][:count]
        selected.extend(rows)
    return selected


def _target_rows(manifest: dict, sample: dict, count: int) -> list[dict]:
    rows = [t for t in manifest["target_pool"] if t["gender"] == sample["gender"]]
    return rows[:count]


def _cases(sample: dict, targets: list[dict]) -> list[dict]:
    target_a = str(Path(targets[0]["path"]))
    target_b = str(Path(targets[1]["path"])) if len(targets) > 1 else target_a
    base = {"target": "source", "ar_target": None, "cfg1": 0.7, "cfg2": 0.7,
            "projection": "smooth", "convert_style": True,
            "stage2_zero_condition": None, "note": "built-in reference"}
    cases = [
        {**base, "id": "base"},
        {**base, "id": "ar_target_a", "ar_target": target_a,
         "note": "external AR target supplied but must be ignored"},
        {**base, "id": "ar_target_b", "ar_target": target_b,
         "note": "second external AR target must also be ignored"},
        {**base, "id": "cfg2_high", "cfg2": 2.8,
         "note": "cfg2 is unused in the built-in random-voice branch"},
        {**base, "id": "projection_token", "projection": "token",
         "note": "projection is unused in the built-in random-voice branch"},
        {**base, "id": "stage2_source_condition", "stage2_zero_condition": False,
         "note": "decoupling check: source prompt/style must change output"},
        {**base, "id": "target_pool_a", "target": target_a,
         "note": "CFM target identity must matter for the self-target baseline"},
    ]
    if sample["gender"] == "M":
        cases += [
            {**base, "id": "cfg1_low", "cfg1": 0.2,
             "note": "cfg1 must change the built-in output"},
            {**base, "id": "cfg1_high", "cfg1": 1.2,
             "note": "cfg1 must change the built-in output"},
            {**base, "id": "no_convert_style", "convert_style": False,
             "note": "non-convert_style branch must bypass AR entirely"},
        ]
    return cases


def _run_case(case: dict, sample: dict, ctx: dict) -> dict:
    case_id = f"{sample['id']}__{case['id']}"
    out_dir: Path = ctx["out_dir"]
    audio = out_dir / "audio" / f"{case_id}.wav"
    raw = out_dir / "raw" / f"{case_id}.npy"
    meta_path = out_dir / "meta" / f"{case_id}.json"
    log_path = out_dir / "logs" / f"{case_id}.log"
    for path in (audio, raw, meta_path, log_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    target = sample["path"] if case["target"] == "source" else case["target"]
    cmd = [
        sys.executable, str(INFER_ENTRY),
        "--repo", str(CORE_REPO),
        "--source", sample["path"],
        "--target", str(target),
        "--out", str(audio),
        "--raw-out", str(raw),
        "--meta-out", str(meta_path),
        "--projection", case["projection"],
        "--steps", str(ctx["steps"]),
        "--cfg1", str(case["cfg1"]),
        "--cfg2", str(case["cfg2"]),
        "--convert-style", "true" if case["convert_style"] else "false",
        "--anonymization-only", "true",
        "--vocoder-clamp", "false",
        "--seed", str(ctx["seed"]),
        "--device", "cpu",
    ]
    if case["ar_target"]:
        cmd += ["--ar-target", str(case["ar_target"])]
    if case["stage2_zero_condition"] is not None:
        cmd += ["--stage2-zero-condition",
                "true" if case["stage2_zero_condition"] else "false"]
    env = dict(os.environ)
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    env.update({
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "PYTHONUNBUFFERED": "1",
        "CUDA_VISIBLE_DEVICES": "",
    })
    started = time.time()
    try:
        with log_path.open("w", encoding="utf-8") as log:
            proc = subprocess.run(cmd, cwd=str(CORE_REPO), env=env, stdout=log,
                                  stderr=subprocess.STDOUT, timeout=ctx["timeout"])
        returncode = proc.returncode
        timed_out = False
    except subprocess.TimeoutExpired:
        returncode = None
        timed_out = True
    record = {
        **case,
        "case_id": case_id,
        "sample_id": sample["id"],
        "sample_gender": sample["gender"],
        "target_path": str(target),
        "status": "error" if timed_out else ("ok" if returncode == 0 and meta_path.exists() else "error"),
        "returncode": returncode,
        "error": "timeout" if timed_out else None,
        "wall_seconds": round(time.time() - started, 2),
    }
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        diagnostics = meta.get("diagnostics", {})
        record.update({
            "status": "ok" if meta.get("status") == "ok" else "error",
            "error": meta.get("error"),
            "raw_sha256": meta.get("raw_sha256"),
            "duration_sec": meta.get("duration_sec"),
            "raw_peak": meta.get("raw_stats", {}).get("peak"),
            "inference_seconds": meta.get("inference_seconds"),
            "ar_generate_calls": diagnostics.get("ar_generate_calls"),
            "ar_target_used": diagnostics.get("ar_target_used"),
            "ar_calls": diagnostics.get("ar_calls"),
            "cfm_zero_condition_effective": diagnostics.get("cfm_zero_condition_effective"),
            "cfm_prompt_frames": [
                call.get("prompt_frames") for call in diagnostics.get("cfm_calls", [])
            ],
            "cfm_cfg": [call.get("cfg") for call in diagnostics.get("cfm_calls", [])],
        })
    return record


def _invariants(records: list[dict]) -> list[dict]:
    checks = []

    def add(name: str, passed: bool, detail: str) -> None:
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    for sample_id in dict.fromkeys(r["sample_id"] for r in records):
        rows = [r for r in records if r["sample_id"] == sample_id and r["status"] == "ok"]
        by_id = {r["id"]: r for r in rows}
        base = by_id.get("base")
        if base is None:
            add(f"{sample_id}: base", False, "base run missing")
            continue
        equality_ids = ["ar_target_a", "ar_target_b", "cfg2_high", "projection_token"]
        equal = [by_id[i]["raw_sha256"] for i in equality_ids
                 if i in by_id and by_id[i]["raw_sha256"] == base["raw_sha256"]]
        expected = [i for i in equality_ids if i in by_id]
        add(f"{sample_id}: ignored inputs leave raw waveform unchanged",
            len(equal) == len(expected),
            f"identical to base: {equal}; expected {expected}")
        ar_zero = all(
            call["target_tokens"] == 0 and not call["uses_external_target"]
            for row in rows for call in (row.get("ar_calls") or [])
        )
        add(f"{sample_id}: AR receives an empty external target", ar_zero,
            "all recorded AR calls have target_tokens=0")
        prompt_equal = len({tuple(by_id[i]["cfm_prompt_frames"]) for i in expected + ["base"]
                            if i in by_id}) == 1
        add(f"{sample_id}: external AR target does not change CFM prompt length",
            prompt_equal, f"prompt_frames={base.get('cfm_prompt_frames')}")
        stage2 = by_id.get("stage2_source_condition")
        add(f"{sample_id}: source-condition override changes output",
            stage2 is not None and stage2["raw_sha256"] != base["raw_sha256"],
            "stage2_zero_condition=False must differ from base")
        target = by_id.get("target_pool_a")
        add(f"{sample_id}: CFM target identity changes output",
            target is not None and target["raw_sha256"] != base["raw_sha256"],
            "target=pool must differ from target=source")
        if "cfg1_low" in by_id:
            add(f"{sample_id}: cfg1 changes output",
                by_id["cfg1_low"]["raw_sha256"] != base["raw_sha256"]
                and by_id["cfg1_high"]["raw_sha256"] != base["raw_sha256"],
                "cfg1=0.2 and 1.2 must both differ from 0.7")
            add(f"{sample_id}: non-convert_style bypasses AR",
                by_id["no_convert_style"]["ar_generate_calls"] == 0,
                f"ar_generate_calls={by_id['no_convert_style']['ar_generate_calls']}")
    return checks


def audit_baseline(data_dir: Path = DATA_DIR, out_dir: Path | None = None,
                   steps: int = 5, samples_per_gender: int = 1,
                   workers: int = 3, seed: int = 1234,
                   timeout: int = 2400) -> Path:
    manifest_path = data_dir.resolve() / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    samples = _sample_rows(manifest, samples_per_gender)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = (out_dir or WORK_DIR / "audit" / f"baseline_{stamp}").resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    ctx = {"out_dir": run_dir, "steps": steps, "seed": seed, "timeout": timeout}

    jobs = []
    for sample in samples:
        targets = _target_rows(manifest, sample, 2)
        if len(targets) < 2:
            raise RuntimeError(f"target pool too small for {sample['id']}")
        for case in _cases(sample, targets):
            jobs.append((case, sample))
    print(f"audit dir: {run_dir}")
    print(f"samples: {[s['id'] for s in samples]}; cases: {len(jobs)}; steps: {steps}")

    records = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_run_case, case, sample, ctx) for case, sample in jobs]
        for index, future in enumerate(as_completed(futures), 1):
            record = future.result()
            records.append(record)
            print(f"[{record['status']}] {index}/{len(jobs)} {record['case_id']} "
                  f"raw={str(record.get('raw_sha256'))[:12]} "
                  f"ar_calls={record.get('ar_generate_calls')} "
                  f"ar_target_used={record.get('ar_target_used')}")

    records.sort(key=lambda r: (r["sample_id"], r["id"]))
    checks = _invariants(records)
    payload = {
        "schema": "a095.baseline_audit.v1",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "manifest": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "steps": steps,
        "seed": seed,
        "samples": [s["id"] for s in samples],
        "core_files": {
            name: sha256_file(CORE_REPO / name)
            for name in ("inference_v2.py", "modules/v2/vc_wrapper.py",
                         "modules/v2/cfm.py", "modules/bigvgan/bigvgan.py")
        },
        "checks": checks,
        "records": records,
    }
    (run_dir / "baseline_audit.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2)
    )

    lines = ["# Seed-VC Built-in Anonymization Baseline Audit", ""]
    lines.append(f"- Created: {payload['created_at']}")
    lines.append(f"- Manifest: `{manifest_path}`")
    lines.append(f"- Samples: {payload['samples']}; steps: {steps}; seed: {seed}")
    lines.append("")
    lines.append("## Invariants")
    lines.append("")
    lines.append("| Check | Result | Detail |")
    lines.append("| --- | --- | --- |")
    for check in checks:
        lines.append(f"| {check['name']} | {'PASS' if check['passed'] else 'FAIL'} | "
                     f"{check['detail']} |")
    lines.append("")
    lines.append("## Runs")
    lines.append("")
    lines.append("| Sample | Case | Target | AR target | cfg | proj | AR calls | target tokens | "
                 "CFM zero | prompt frames | raw peak | raw sha256 |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for record in records:
        ar_tokens = sorted({
            call["target_tokens"] for call in (record.get("ar_calls") or [])
        })
        lines.append(
            f"| {record['sample_id']} | {record['id']} | "
            f"`{Path(record['target_path']).name}` | "
            f"`{Path(record['ar_target']).name if record.get('ar_target') else 'none'}` | "
            f"({record['cfg1']},{record['cfg2']}) | {record['projection']} | "
            f"{record.get('ar_generate_calls')} | {ar_tokens} | "
            f"{record.get('cfm_zero_condition_effective')} | "
            f"{record.get('cfm_prompt_frames')} | {record.get('raw_peak')} | "
            f"`{str(record.get('raw_sha256'))[:16]}` |"
        )
    lines.append("")
    lines.append("## Core file hashes")
    lines.append("")
    for name, digest in payload["core_files"].items():
        lines.append(f"- `{name}`: `{digest}`")
    (run_dir / "baseline_audit.md").write_text("\n".join(lines), encoding="utf-8")
    failed = [check for check in checks if not check["passed"]]
    print(f"checks: {len(checks) - len(failed)} passed, {len(failed)} failed")
    for check in failed:
        print(f"FAIL: {check['name']} — {check['detail']}")
    return run_dir