"""Batch runner with concurrency, device selection, and resource monitoring."""
from __future__ import annotations

import csv
import json
import os
import random
import shutil
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import torch

from .methods import METHODS_CONFIG, Method, load_methods, select_methods
from .paths import CORE_REPO, DATA_DIR, RESULTS_DIR, WHISPER_DIR, ensure_work_dirs
from .prepare_data import sha256_file

INFER_ENTRY = Path(__file__).with_name("infer_entry.py")
METRIC_FIELDS = [
    "cam_similarity", "wer", "ref_words", "substitutions", "deletions", "insertions",
    "duration_ratio", "rms_dbfs", "peak_dbfs", "clipped_ratio", "silent_ratio",
    "output_duration_sec", "output_sample_rate",
]


class ResourceMonitor(threading.Thread):
    def __init__(self, pid: int, interval: float = 0.5):
        super().__init__(daemon=True)
        self.pid = pid
        self.interval = interval
        self.stop_event = threading.Event()
        self.samples: list[tuple[float, float, float]] = []
        self.peak_rss_mb = 0.0
        self.peak_gpu_mb = 0.0
        self._start = time.monotonic()
        self._gpu_tick = 0.0
        self._pids: set[int] = {pid}

    def _group_pids(self) -> set[int]:
        pids = set()
        for entry in Path("/proc").iterdir():
            if not entry.name.isdigit():
                continue
            try:
                data = (entry / "stat").read_text()
                after = data.rsplit(")", 1)[1].split()
                if int(after[2]) == self.pid:
                    pids.add(int(entry.name))
            except (OSError, IndexError, ValueError):
                continue
        return pids or {self.pid}

    def _rss_mb(self, pids: set[int]) -> float:
        total = 0
        for pid in pids:
            try:
                pages = int((Path("/proc") / str(pid) / "statm").read_text().split()[1])
                total += pages * os.sysconf("SC_PAGE_SIZE")
            except (OSError, IndexError, ValueError):
                continue
        return total / (1 << 20)

    def _gpu_mb(self, pids: set[int]) -> float:
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-compute-apps=pid,used_memory",
                 "--format=csv,noheader,nounits"],
                text=True, timeout=5, stderr=subprocess.DEVNULL,
            )
        except (OSError, subprocess.SubprocessError):
            return 0.0
        total = 0.0
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) in pids:
                total += float(parts[1])
        return total

    def run(self) -> None:
        self._pids = self._group_pids()
        while not self.stop_event.is_set():
            elapsed = time.monotonic() - self._start
            pids = self._group_pids()
            self._pids = pids
            rss = self._rss_mb(pids)
            gpu = 0.0
            if time.monotonic() - self._gpu_tick >= 2.0:
                gpu = self._gpu_mb(pids)
                self._gpu_tick = time.monotonic()
            self.peak_rss_mb = max(self.peak_rss_mb, rss)
            self.peak_gpu_mb = max(self.peak_gpu_mb, gpu)
            self.samples.append((round(elapsed, 3), round(rss, 1), round(gpu, 1)))
            self.stop_event.wait(self.interval)

    def stop(self) -> None:
        self.stop_event.set()
        self.join(timeout=5)

    def write_csv(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["elapsed_sec", "rss_mb", "gpu_used_mb"])
            writer.writerows(self.samples)


def _child_env(device: str, threads: int) -> dict:
    env = dict(os.environ)
    # pydub shells out to ffmpeg for the official streaming MP3 branch; the
    # venv provides it via imageio-ffmpeg but its bin dir is not on PATH when
    # the interpreter is invoked by absolute path.
    venv_bin = str(Path(sys.executable).parent)
    env["PATH"] = venv_bin + os.pathsep + env.get("PATH", "")
    env["HF_HOME"] = env.get("HF_HOME", str(Path.home() / ".cache" / "huggingface"))
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["PYTHONUNBUFFERED"] = "1"
    env["OMP_NUM_THREADS"] = str(threads)
    env["MKL_NUM_THREADS"] = str(threads)
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    return env


def _select_samples(samples: list[dict], limit: int | None, per_gender: int | None) -> list[dict]:
    if per_gender:
        male = [s for s in samples if s["gender"] == "M"][:per_gender]
        female = [s for s in samples if s["gender"] == "F"][:per_gender]
        return male + female
    return samples[:limit] if limit else samples


def _resolve_path(expression: str, sample: dict, ar_ref: dict | None,
                  random_target: dict | None) -> Path | None:
    if expression in ("", "none"):
        return None
    if expression == "source":
        return Path(sample["path"])
    if expression == "ar_ref":
        if ar_ref is None:
            raise RuntimeError("method requests ar_ref but the manifest has no ar_refs")
        return Path(ar_ref["path"])
    if expression == "random_pool":
        if random_target is None:
            raise RuntimeError("method requests random_pool but the manifest has no target_pool")
        return Path(random_target["path"])
    return Path(expression)


def _pick_random_target(manifest: dict, sample: dict, seed: int) -> dict | None:
    pool = manifest.get("target_pool") or []
    if not pool:
        return None
    rng = random.Random(f"{seed}:{sample['id']}")
    return pool[rng.randrange(len(pool))]


def _provenance(manifest: dict, methods_config: dict, methods_path: Path) -> dict:
    core_files = ["inference_v2.py", "run.sh", "modules/v2/vc_wrapper.py",
                  "modules/v2/cfm.py", "modules/bigvgan/bigvgan.py",
                  "modules/astral_quantization/default_model.py"]
    package_files = sorted(Path(__file__).parent.glob("*.py"))
    return {
        "core_repo": str(CORE_REPO),
        "core_files": {
            name: {"sha256": sha256_file(CORE_REPO / name), "bytes": (CORE_REPO / name).stat().st_size}
            for name in core_files if (CORE_REPO / name).exists()
        },
        "package_files": {
            path.name: {"sha256": sha256_file(path), "bytes": path.stat().st_size}
            for path in package_files
        },
        "methods_config": str(methods_path),
        "methods_config_sha256": methods_config.get("_sha256"),
        "manifest_sha256": manifest.get("_sha256"),
        "whisper_dir": str(WHISPER_DIR),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


def _write_run_meta(path: Path, run: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(run, ensure_ascii=False, indent=2))


def _available_memory_gb() -> float:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / (1 << 20)
    except OSError:
        pass
    return 4.0


def _run_job(method: Method, sample: dict, ctx: dict) -> dict:
    run_dir: Path = ctx["run_dir"]
    run_id: str = ctx["run_id"]
    seed: int = ctx["seed"]
    steps: int = ctx["steps"]
    device: str = ctx["device"]
    threads: int = ctx["threads"]
    timeout: int = ctx["timeout"]
    manifest: dict = ctx["manifest"]
    ar_refs: dict = ctx["ar_refs"]
    random_target: dict | None = ctx["random_targets"].get(sample["id"])

    ar_ref = ar_refs.get(manifest.get("ar_pairing", {}).get(sample["gender"], ""))
    source_path = Path(sample["path"])
    out_path = run_dir / "audio" / method.id / f"{sample['id']}.wav"
    raw_path = run_dir / "raw" / method.id / f"{sample['id']}.npy"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "logs" / f"{method.id}__{sample['id']}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path = run_dir / "meta" / f"{method.id}__{sample['id']}.json"
    if method.kind == "copy":
        target_path = source_path
        ar_path = None
    else:
        target_path = _resolve_path(method.target, sample, ar_ref, random_target)
        ar_path = _resolve_path(method.ar_target, sample, ar_ref, random_target)

    record = {
        "run_id": run_id,
        "method_id": method.id,
        "method_label": method.label,
        "sample_id": sample["id"],
        "speaker_id": sample["speaker_id"],
        "gender": sample["gender"],
        "transcript": sample["transcript"],
        "ar_ref": str(ar_ref["path"]) if ar_ref else None,
        "ar_target_selected": str(ar_path) if ar_path else None,
        "ar_target_speaker": (random_target or ar_ref or {}).get("speaker_id"),
        "ar_target_utterance": (random_target or ar_ref or {}).get("utterance_id"),
        "seed": seed,
        "steps": steps,
        "device_requested": device,
        "device": ctx["device_label"],
        "target": method.target,
        "ar_target": method.ar_target,
        "projection_mode": method.projection_mode,
        "smooth_kernel": method.smooth_kernel,
        "cfg1": method.scale1,
        "cfg2": method.scale2,
        "convert_style": method.convert_style,
        "anonymization_only": method.anonymization_only,
        "stage2_zero_condition": method.stage2_zero_condition,
        "vocoder_clamp": method.vocoder_clamp,
        "source_path": str(source_path),
        "output_path": str(out_path),
        "raw_path": str(raw_path),
        "status": "running",
        "error": None,
        "inference_seconds": None,
        "wall_seconds": None,
        "peak_rss_mb": None,
        "peak_gpu_mem_mb": None,
        "ar_target_used": None,
        "ar_generate_calls": None,
        "cfm_zero_condition_effective": None,
        "vocoder_call_count": None,
        "vocoder_preclamp_peak_max": None,
        "cfm_output_mel_peak_max": None,
        "cfm_output_mel_abs_mean": None,
        "prompt_abs_mean": None,
        "style_abs_mean": None,
        "source_mel_abs_mean": None,
        "target_mel_abs_mean": None,
        "raw_peak": None,
        "raw_abs_gt1_ratio": None,
        "raw_rms_dbfs": None,
    }

    started = time.monotonic()
    if method.kind == "copy":
        shutil.copyfile(source_path, out_path)
        record.update({
            "status": "ok",
            "wall_seconds": round(time.monotonic() - started, 4),
            "inference_seconds": 0.0,
            "peak_rss_mb": 0.0,
            "peak_gpu_mem_mb": 0.0,
            "raw_path": None,
        })
        return record

    cmd = [
        sys.executable, str(INFER_ENTRY),
        "--repo", str(CORE_REPO),
        "--source", str(source_path),
        "--target", str(target_path),
        "--out", str(out_path),
        "--raw-out", str(raw_path),
        "--meta-out", str(meta_path),
        "--projection", method.projection_mode,
        "--smooth-kernel", str(method.smooth_kernel),
        "--steps", str(steps),
        "--cfg1", str(method.scale1),
        "--cfg2", str(method.scale2),
        "--convert-style", "true" if method.convert_style else "false",
        "--anonymization-only", "true" if method.anonymization_only else "false",
        "--vocoder-clamp", "true" if method.vocoder_clamp else "false",
        "--seed", str(seed),
        "--device", device,
        "--length-adjust", str(method.extra.get("length_adjust", 1.0)),
        "--top-p", str(method.extra.get("top_p", 0.9)),
        "--temperature", str(method.extra.get("temperature", 1.0)),
        "--repetition-penalty", str(method.extra.get("repetition_penalty", 1.0)),
    ]
    if ar_path is not None:
        cmd += ["--ar-target", str(ar_path)]
    if method.stage2_zero_condition is not None:
        cmd += ["--stage2-zero-condition",
                "true" if method.stage2_zero_condition else "false"]

    env = _child_env(device, threads)
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(
            cmd, cwd=str(CORE_REPO), env=env, stdout=log,
            stderr=subprocess.STDOUT, start_new_session=True,
        )
        monitor = ResourceMonitor(proc.pid)
        monitor.start()
        status, error = "ok", None
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            status, error = "timeout", f"exceeded {timeout}s"
            _kill_group(proc)
        finally:
            monitor.stop()
        if proc.returncode not in (0, None) and status == "ok":
            status = "error"
            error = f"exit code {proc.returncode}"
    wall = round(time.monotonic() - started, 3)
    monitor.write_csv(run_dir / "resources" / f"{method.id}__{sample['id']}.csv")
    record.update({
        "status": status,
        "error": error,
        "wall_seconds": wall,
        "peak_rss_mb": round(monitor.peak_rss_mb, 1),
        "peak_gpu_mem_mb": round(monitor.peak_gpu_mb, 1),
    })
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        diagnostics = meta.get("diagnostics", {})
        record["inference_seconds"] = meta.get("inference_seconds")
        record["device"] = meta.get("device", ctx["device_label"])
        record["dtype"] = meta.get("dtype")
        record["raw_path"] = meta.get("raw_output", record["raw_path"])
        record["ar_target_used"] = diagnostics.get("ar_target_used")
        record["ar_generate_calls"] = diagnostics.get("ar_generate_calls")
        record["cfm_zero_condition_effective"] = diagnostics.get("cfm_zero_condition_effective")
        record["vocoder_call_count"] = diagnostics.get("vocoder_call_count")
        record["vocoder_preclamp_peak_max"] = diagnostics.get("vocoder_preclamp_peak_max")
        record["cfm_output_mel_peak_max"] = diagnostics.get("cfm_output_mel_peak_max")
        cfm_calls = diagnostics.get("cfm_calls") or []
        last_cfm = cfm_calls[-1] if cfm_calls else {}
        mel_calls = diagnostics.get("mel_calls") or []
        record["cfm_output_mel_abs_mean"] = (last_cfm.get("output_mel_stats") or {}).get("abs_mean")
        record["prompt_abs_mean"] = last_cfm.get("prompt_abs_mean")
        record["style_abs_mean"] = last_cfm.get("style_abs_mean")
        if mel_calls:
            record["source_mel_abs_mean"] = (mel_calls[0].get("mel_stats") or {}).get("abs_mean")
            record["target_mel_abs_mean"] = (mel_calls[-1].get("mel_stats") or {}).get("abs_mean")
        record["raw_peak"] = meta.get("raw_stats", {}).get("peak")
        record["raw_abs_gt1_ratio"] = meta.get("raw_stats", {}).get("abs_gt1_ratio")
        record["raw_rms_dbfs"] = meta.get("raw_stats", {}).get("rms_dbfs")
        if meta.get("status") != "ok" and status == "ok":
            record["status"] = "error"
            record["error"] = meta.get("error", "inference failed")
    if record["status"] != "ok":
        record["status"] = status if status != "ok" else record["status"]
    return record


def run_experiments(
    data_dir: Path = DATA_DIR,
    out_dir: Path | None = None,
    method_ids: str | None = None,
    methods_config_path: Path | None = None,
    device: str = "auto",
    steps: int | None = None,
    seed: int | None = None,
    limit: int | None = None,
    per_gender: int | None = None,
    threads: int = 2,
    workers: int = 1,
    timeout: int = 3600,
    run_id: str | None = None,
    resume: bool = True,
    skip_metrics: bool = False,
) -> Path:
    ensure_work_dirs()
    data_dir = data_dir.resolve()
    manifest_path = data_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"manifest not found: {manifest_path}; run prepare-data first")
    manifest = json.loads(manifest_path.read_text())
    manifest["_sha256"] = sha256_file(manifest_path)

    methods_path = (methods_config_path or METHODS_CONFIG).resolve()
    methods_config, methods = load_methods(methods_path)
    methods_config["_sha256"] = sha256_file(methods_path)
    methods = select_methods(methods, method_ids)

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but torch.cuda.is_available() is False")
    if device == "cpu" and torch.cuda.is_available():
        print("device=cpu: child runs get CUDA_VISIBLE_DEVICES='' so CPU memory patches apply")
    device_label = "cuda" if (device == "auto" and torch.cuda.is_available()) else (
        "cpu" if device == "auto" else device
    )
    if device_label != "cpu":
        workers = 1
        print("non-CPU device: forcing workers=1")
    mem_gb = _available_memory_gb()
    max_safe = max(1, int(mem_gb // 2.5))
    if workers > max_safe:
        print(f"workers={workers} exceeds safe estimate from {mem_gb:.1f} GB available; "
              f"reducing to {max_safe}")
        workers = max_safe
    workers = max(1, min(workers, len(methods) * max(len(_select_samples(manifest['samples'], limit, per_gender)), 1)))

    if run_id is None:
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + f"_{device_label}"
    run_dir = (out_dir or RESULTS_DIR / run_id).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    previous_meta = None
    if resume and (run_dir / "run.json").exists():
        try:
            previous_meta = json.loads((run_dir / "run.json").read_text())
        except (OSError, json.JSONDecodeError):
            previous_meta = None

    samples = _select_samples(manifest["samples"], limit, per_gender)
    ar_refs = manifest.get("ar_refs") or {}
    defaults = methods_config["defaults"]
    run_steps = steps or defaults["diffusion_steps"]
    run_seed = defaults["seed"] if seed is None else seed

    random_targets = {
        sample["id"]: _pick_random_target(manifest, sample, run_seed)
        for sample in samples
    }

    run_meta = {
        "schema": "a095.experiment.run.v2",
        "run_id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "argv": sys.argv,
        "device_requested": device,
        "device_effective": device_label,
        "steps": run_steps,
        "seed": run_seed,
        "threads": threads,
        "workers": workers,
        "timeout_sec": timeout,
        "samples": [s["id"] for s in samples],
        "methods": [m.id for m in methods],
        "manifest": str(manifest_path),
        "methods_config": str(methods_path),
        "random_targets": {
            sid: ({
                "id": t["id"], "speaker_id": t["speaker_id"], "path": t["path"],
                "utterance_id": t.get("utterance_id"),
            } if t else None)
            for sid, t in random_targets.items()
        },
        "provenance": _provenance(manifest, methods_config, methods_path),
    }
    if previous_meta:
        prior = {
            "created_at": previous_meta.get("created_at"),
            "argv": previous_meta.get("argv"),
            "workers": previous_meta.get("workers"),
            "threads": previous_meta.get("threads"),
            "methods": previous_meta.get("methods"),
            "samples": previous_meta.get("samples"),
        }
        run_meta["resume_history"] = list(previous_meta.get("resume_history") or []) + [prior]
    _write_run_meta(run_dir / "run.json", run_meta)
    print(f"run dir: {run_dir}")
    print(f"samples: {[s['id'] for s in samples]}")
    print(f"methods: {[m.id for m in methods]}")
    print(f"workers: {workers}, threads/worker: {threads}")

    runs_jsonl = run_dir / "runs.jsonl"
    completed = set()
    if resume and runs_jsonl.exists():
        for line in runs_jsonl.read_text().splitlines():
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if record.get("status") == "ok":
                completed.add((record["method_id"], record["sample_id"]))
        if completed:
            print(f"resume: {len(completed)} completed runs")
    ctx = {
        "run_dir": run_dir,
        "run_id": run_id,
        "seed": run_seed,
        "steps": run_steps,
        "device": device,
        "device_label": device_label,
        "threads": threads,
        "timeout": timeout,
        "manifest": manifest,
        "ar_refs": ar_refs,
        "random_targets": random_targets,
    }
    jobs = [(method, sample) for method in methods for sample in samples
            if (method.id, sample["id"]) not in completed]
    write_lock = threading.Lock()
    progress = {"done": 0, "total": len(jobs)}

    def execute(method: Method, sample: dict) -> dict:
        try:
            return _run_job(method, sample, ctx)
        except Exception as exc:
            return {
                "run_id": run_id, "method_id": method.id, "method_label": method.label,
                "sample_id": sample["id"], "speaker_id": sample["speaker_id"],
                "gender": sample["gender"], "transcript": sample["transcript"],
                "status": "error", "error": f"{type(exc).__name__}: {exc}",
                "wall_seconds": None, "inference_seconds": None,
                "source_path": sample["path"], "output_path": None,
            }

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(execute, method, sample) for method, sample in jobs]
        for future in as_completed(futures):
            record = future.result()
            with write_lock:
                with runs_jsonl.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                progress["done"] += 1
                print(f"[{record['status']}] {progress['done']}/{progress['total']} "
                      f"{record['method_id']} / {record['sample_id']} "
                      f"wall={record.get('wall_seconds')}s "
                      f"rss={record.get('peak_rss_mb')}MB "
                      f"raw_peak={record.get('raw_peak')}")
                if record["status"] != "ok":
                    log_path = run_dir / "logs" / f"{record['method_id']}__{record['sample_id']}.log"
                    print(f"  log: {log_path}")

    if not skip_metrics:
        compute_metrics(run_dir, whisper_device="cpu" if device_label == "cpu" else None)
    return run_dir


def _kill_group(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=5)


def compute_metrics(run_dir: Path, whisper_device: str | None = None) -> Path:
    from .metrics import MetricComputer

    run_dir = run_dir.resolve()
    records = [json.loads(line) for line in (run_dir / "runs.jsonl").read_text().splitlines()
               if line.strip()]
    ok_records = [r for r in records if r.get("status") == "ok"]
    if not ok_records:
        raise RuntimeError(f"no successful runs in {run_dir}")

    computer = MetricComputer(whisper_device=whisper_device)
    rows = []
    for index, record in enumerate(ok_records, 1):
        try:
            metric = computer.evaluate(
                Path(record["source_path"]), Path(record["output_path"]), record["transcript"],
                raw_path=Path(record["raw_path"]) if record.get("raw_path") else None,
                ar_target_path=Path(record["ar_target_selected"]) if record.get("ar_target_selected") else None,
            )
            row = dict(record)
            row.update(metric)
            row["metric_status"] = "ok"
            print(f"metrics [{index}/{len(ok_records)}] {record['method_id']} / {record['sample_id']}: "
                  f"CAM++={metric['cam_similarity']:.4f} ECAPA={metric['ecapa_similarity']:.4f} "
                  f"WER={metric['wer']}")
        except Exception as exc:
            row = dict(record)
            row.update({"metric_status": "error", "metric_error": f"{type(exc).__name__}: {exc}"})
            print(f"metrics [{index}/{len(ok_records)}] {record['method_id']} / {record['sample_id']}: ERROR {exc}")
        rows.append(row)

    csv_path = run_dir / "metrics.csv"
    fieldnames = list(dict.fromkeys([key for row in rows for key in row.keys()]))
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    (run_dir / "metrics.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2))
    print(f"wrote {csv_path}")
    return csv_path