"""HTTP layer for the A045 watermark service (TA contract, decision D008).

One synchronous endpoint, ``POST /process``, because the frontend has no polling
protocol (docs/算法接入规范.md §4).  The server never trusts the upload: it caps
size, decodes the WAV itself, checks container / rate / length / channels /
finiteness, re-derives every parameter, ignores the client filename for paths,
and gives each job an isolated directory addressed by an opaque task id.

Resource posture on the CPU-only deployment: models load once, one job at a
time behind a lock, cooperative deadline at stage boundaries, artefacts swept
by a background thread.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
import shutil
import subprocess
import threading
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from . import caliber as CAL
from . import settings as S
from .errors import JobTimeout, PipelineError

TASK_ID_RE = re.compile(r"^[0-9a-f]{32}$")
SAFE_NAME_RE = re.compile(r"^(?!.*\.\.)[A-Za-z0-9._-]{1,96}$")
MESSAGE_RE = re.compile(r"^[01]{16}$")
SERVICE_VERSION = "0.4.0-stage4"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _finite(value):
    """Strict-JSON guard: python would otherwise write the bare token Infinity."""
    if isinstance(value, dict):
        return {k: _finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _git_state(repo: Path) -> dict:
    def run(*args):
        try:
            out = subprocess.run(["git", "-C", str(repo), *args], capture_output=True,
                                 text=True, timeout=5)
        except Exception:
            return None
        return out.stdout.strip() if out.returncode == 0 else None
    head = run("rev-parse", "--short", "HEAD")
    return {"commit": head, "dirty": bool(run("status", "--porcelain")) if head else None}


def sanitised_upload_name(name: str | None) -> str:
    """Report-only. Strips any path and every character that could steer a path."""
    if not name:
        return ""
    base = os.path.basename(str(name).replace("\\", "/"))
    return re.sub(r"[^A-Za-z0-9 ._\-]", "_", base)[:96]


class Limits:
    """Runtime copy of the caps, so a test can shrink them without touching env."""

    def __init__(self, **over):
        self.max_upload_mb = float(over.get("max_upload_mb", S.MAX_UPLOAD_MB))
        self.max_bytes = int(self.max_upload_mb * 1024 * 1024)
        self.max_seconds = float(over.get("max_seconds", S.MAX_SECONDS))
        self.min_seconds = float(over.get("min_seconds", S.MIN_SECONDS))
        self.queue_wait_s = float(over.get("queue_wait_s", S.QUEUE_WAIT_S))
        self.job_timeout_s = float(over.get("job_timeout_s", S.JOB_TIMEOUT_S))
        self.ttl_s = float(over.get("artefact_ttl_s", S.ARTEFACT_TTL_S))
        self.max_tasks = int(over.get("artefact_max_tasks", S.ARTEFACT_MAX_TASKS))

    def as_dict(self) -> dict:
        return {"max_upload_mb": self.max_upload_mb, "max_seconds": self.max_seconds,
                "min_seconds": self.min_seconds, "job_timeout_s": self.job_timeout_s,
                "queue_wait_s": self.queue_wait_s, "artefact_ttl_s": self.ttl_s,
                "artefact_max_tasks": self.max_tasks, "concurrent_jobs": 1,
                "torch_threads": S.TORCH_THREADS,
                "accepted": "WAV / PCM, 8-48 kHz, 1-8 channels (downmixed to mono at 16 kHz)"}


class Service:
    """Owns the pipeline, the single execution slot and the artefact store."""

    def __init__(self, pipeline, artefact_dir: Path | None = None,
                 limits: Limits | None = None):
        self.pipeline = pipeline
        self.dir = Path(artefact_dir or S.ARTEFACT_DIR)
        self.limits = limits or Limits()
        self.slot = threading.Lock()
        self.started_at = time.time()
        self.provenance: dict = {}
        self.jobs = 0
        self.errors = 0
        self._stop = threading.Event()
        self._sweeper: threading.Thread | None = None

    # -- lifecycle -------------------------------------------------------------

    def boot(self) -> dict:
        self.dir.mkdir(parents=True, exist_ok=True)
        self.provenance = dict(self.pipeline.startup())
        self.provenance["git"] = _git_state(S.REPO)
        self.provenance["service_version"] = SERVICE_VERSION
        self.sweep()
        self._sweeper = threading.Thread(target=self._sweep_loop, daemon=True)
        self._sweeper.start()
        return self.provenance

    def shutdown(self) -> None:
        self._stop.set()

    def _sweep_loop(self) -> None:
        while not self._stop.wait(S.SWEEP_INTERVAL_S):
            try:
                self.sweep()
            except Exception:  # a failed sweep must never take the service down
                pass

    def sweep(self) -> int:
        """Delete task directories past their TTL, then trim the oldest over the cap."""
        if not self.dir.is_dir():
            return 0
        entries = [p for p in self.dir.iterdir() if p.is_dir() and TASK_ID_RE.match(p.name)]
        now = time.time()
        removed = 0
        for path in entries:
            try:
                expired = now - path.stat().st_mtime > self.limits.ttl_s
            except OSError:
                continue
            if expired:
                shutil.rmtree(path, ignore_errors=True)
                removed += 1
        survivors = [p for p in entries if p.exists()]
        surplus = len(survivors) - self.limits.max_tasks
        if surplus > 0:
            survivors.sort(key=lambda p: p.stat().st_mtime)
            for path in survivors[:surplus]:
                shutil.rmtree(path, ignore_errors=True)
                removed += 1
        return removed

    # -- validation ------------------------------------------------------------

    def decode_audio(self, payload: bytes, filename: str | None):
        from .pipeline import to_mono_16k

        if not payload:
            raise PipelineError("上传的音频文件为空。")
        if len(payload) > self.limits.max_bytes:
            raise PipelineError(
                f"文件超过 {self.limits.max_upload_mb:g} MB 上限（收到 "
                f"{len(payload) / 1048576:.2f} MB）。", status=413)
        try:
            info = sf.info(io.BytesIO(payload))
        except Exception as exc:
            raise PipelineError(
                f"无法读取音频文件（{exc.__class__.__name__}）。请上传未压缩 WAV。") from exc
        if info.format != "WAV":
            raise PipelineError(
                f"只接受 WAV 容器，收到 {info.format}。请先转换为 16 kHz / 单声道 / PCM_16 WAV。")
        try:
            wave, sample_rate = sf.read(io.BytesIO(payload), dtype="float32", always_2d=True)
        except Exception as exc:
            raise PipelineError(f"WAV 解码失败：{exc}") from exc
        if wave.ndim != 2 or not 1 <= wave.shape[1] <= 8:
            raise PipelineError("声道数必须在 1-8 之间。")
        if not np.isfinite(wave).all():
            raise PipelineError("音频样本包含 NaN/Inf，已拒绝。")
        if not (S.MIN_SAMPLE_RATE <= sample_rate <= S.MAX_SAMPLE_RATE):
            raise PipelineError(
                f"采样率需在 {S.MIN_SAMPLE_RATE}-{S.MAX_SAMPLE_RATE} Hz 之间，收到 {sample_rate} Hz。")
        x = to_mono_16k(wave, int(sample_rate))
        seconds = x.shape[-1] / S.SR
        if seconds < self.limits.min_seconds:
            raise PipelineError(
                f"音频太短（{seconds:.2f} s），至少需要 {self.limits.min_seconds:g} s。")
        if seconds > self.limits.max_seconds:
            raise PipelineError(
                f"音频太长（{seconds:.2f} s）。服务端上限 {self.limits.max_seconds:g} s，"
                "请截取片段后重试。")
        meta = {
            "sha256": hashlib.sha256(payload).hexdigest(),
            "bytes": len(payload),
            "upload_name": sanitised_upload_name(filename),
            "container": info.format,
            "subtype": info.subtype,
            "sample_rate_in": int(sample_rate),
            "channels_in": int(wave.shape[1]),
            "seconds": round(seconds, 3),
            "samples_16k": int(x.shape[-1]),
            "peak_abs_in": float(np.abs(wave).max()),
        }
        return x, meta

    def validate_parameters(self, method_id: str, raw) -> dict:
        if raw is None or (isinstance(raw, str) and not raw.strip()):
            params: dict = {}
        elif isinstance(raw, str):
            try:
                params = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise PipelineError(f"parameters 不是合法 JSON：{exc.msg}") from exc
        else:
            params = raw
        if not isinstance(params, dict):
            raise PipelineError("parameters 必须是 JSON 对象。")

        numeric = (int, float)
        spec = {"message_bits": "bits"}
        if method_id == "patfm":
            spec.update({"rho": "rho", "tonal_offset": "tonal_offset",
                         "smooth_kernel": "kernel", "power_match_to_parallel": "bool"})
        unknown = sorted(set(params) - set(spec))
        if unknown:
            raise PipelineError(
                f"方法 {method_id} 不接受参数：{', '.join(unknown)}。"
                f"可用参数：{', '.join(sorted(spec))}。")

        out: dict = {}
        bits = params.get("message_bits", S.DEFAULT_MESSAGE)
        if not isinstance(bits, str) or not MESSAGE_RE.fullmatch(bits):
            raise PipelineError("message_bits 必须是 16 位 0/1 字符串"
                                "（发布版检测器固定 16 bit，AUDIT A18.5）。")
        out["message_bits"] = bits
        if method_id == "patfm":
            rho = params.get("rho", 0.5)
            if isinstance(rho, bool) or not isinstance(rho, numeric) or not 0.0 <= rho <= 1.0:
                raise PipelineError("rho 需在 0-1 之间。")
            out["rho"] = float(rho)
            offset = params.get("tonal_offset", 0.5)
            if isinstance(offset, bool) or not isinstance(offset, numeric) or not 0.0 <= offset <= 2.0:
                raise PipelineError("tonal_offset 需在 0-2 之间。")
            out["tonal_offset"] = float(offset)
            kernel = params.get("smooth_kernel", 3)
            if isinstance(kernel, bool) or not isinstance(kernel, int) or not 1 <= kernel <= 9 \
                    or kernel % 2 == 0:
                raise PipelineError("smooth_kernel 需为 1-9 之间的奇数整数。")
            out["smooth_kernel"] = int(kernel)
            match = params.get("power_match_to_parallel", False)
            if not isinstance(match, bool):
                raise PipelineError("power_match_to_parallel 需为布尔值。")
            out["power_match_to_parallel"] = match
        return out

    # -- the job ---------------------------------------------------------------

    def run_job(self, method_id: str, x, params: dict, meta: dict, base_url: str) -> dict:
        if not self.slot.acquire(timeout=self.limits.queue_wait_s):
            raise PipelineError(
                "服务同一时刻只运行一个模型任务，"
                f"已等待 {self.limits.queue_wait_s:g} s 仍被占用，请稍后重试。", status=503)
        task_id = uuid.uuid4().hex
        out_dir = self.dir / task_id
        try:
            out_dir.mkdir(parents=True, exist_ok=False)
            deadline = time.time() + self.limits.job_timeout_s
            try:
                result = self.pipeline.run(method_id, x, params, deadline)
            except BaseException:
                shutil.rmtree(out_dir, ignore_errors=True)
                raise

            waveform = np.asarray(result["waveform"], dtype=np.float32).reshape(-1)
            if not np.isfinite(waveform).all():
                raise PipelineError("模型输出包含非有限样本，结果文件已丢弃。")
            audio_name = f"{method_id}_{task_id[:8]}.wav"
            report_name = f"report_{task_id[:8]}.json"
            sf.write(out_dir / audio_name, waveform, S.SR, subtype="PCM_16")

            report = dict(result["report"])
            report.update({
                "task_id": task_id,
                "created_utc_iso": _utc_now(),
                "service_version": SERVICE_VERSION,
                "pipeline_mode": self.provenance.get("pipeline_mode", "unknown"),
                "input": meta,
                "limits": self.limits.as_dict(),
                "caliber": CAL.for_method(method_id),
                "provenance": self.provenance,
                "artefacts_retention": (
                    f"结果文件保存在服务端 {self.dir}/<task_id>/，默认保留 "
                    f"{self.limits.ttl_s / 60:g} 分钟后由后台清理线程删除；"
                    "上游页面关闭或浏览器取消请求都不会中断已在执行的任务，其结果同样按此策略清理。"),
            })
            (out_dir / report_name).write_text(
                json.dumps(_finite(report), indent=2, ensure_ascii=False), encoding="utf-8")

            selected = report["scores"]["selected"]
            snr = report["objective"]["snr_db"]
            prefix = "[STUB 占位数据，非推理结果] " if report["pipeline_mode"] != "real" else ""
            message = (
                f"{prefix}{S.METHOD_TITLES[method_id]} 处理完成："
                f"SNR {'n/a' if snr is None else round(snr, 2)} dB、"
                f"A={round(selected['A'], 4)}、P={round(selected['P'], 4)}"
                f"（原始分数，判读须配同请求的 clean/A_only/P_only 对照列，不使用阈值），"
                f"耗时 {round(report['timings_seconds'].get('total', 0.0), 2)} s。")
            self.jobs += 1
            artifacts = [
                {"kind": "audio", "label": f"水印后音频：{S.METHOD_TITLES[method_id]}",
                 "filename": audio_name, "url": f"{base_url}files/{task_id}/{audio_name}"},
                {"kind": "json", "label": "检测结果与运行记录（原始分数 + 对照列 + 溯源）",
                 "filename": report_name, "url": f"{base_url}files/{task_id}/{report_name}"},
            ]
            return {"message": message, "artifacts": artifacts,
                    "report": report, "task_id": task_id}
        finally:
            self.slot.release()


def _base_url(request: Request) -> str:
    if S.PUBLIC_BASE_URL:
        return S.PUBLIC_BASE_URL if S.PUBLIC_BASE_URL.endswith("/") else S.PUBLIC_BASE_URL + "/"
    return str(request.base_url)


def _fail(service: Service, status: int, detail: str) -> JSONResponse:
    service.errors += 1
    return JSONResponse(status_code=status, content={"error": detail})


def create_app(pipeline=None, artefact_dir: Path | None = None,
               limits: Limits | None = None) -> FastAPI:
    if pipeline is None:
        mode = os.environ.get("A045_PIPELINE", "real")
        if mode == "stub":
            from .stub import StubPipeline
            pipeline = StubPipeline()
        else:
            from .pipeline import RealPipeline
            pipeline = RealPipeline()
    service = Service(pipeline, artefact_dir, limits)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        service.boot()
        try:
            yield
        finally:
            service.shutdown()

    app = FastAPI(title="A045 multiplexed audio watermark service",
                  version=SERVICE_VERSION, lifespan=lifespan)
    app.state.service = service
    app.add_middleware(CORSMiddleware, allow_origins=S.CORS_ORIGINS,
                       allow_credentials=False, allow_methods=["GET", "POST"],
                       allow_headers=["*"])

    @app.get("/healthz")
    async def healthz():
        return {"status": "ok", "service_version": SERVICE_VERSION,
                "pipeline_mode": service.provenance.get("pipeline_mode", "not-started"),
                "uptime_s": round(time.time() - service.started_at, 1),
                "jobs_completed": service.jobs, "errors": service.errors,
                "busy": service.slot.locked(),
                "methods": list(S.METHOD_IDS), "caliber": "raw-scores-only",
                "limits": service.limits.as_dict()}

    @app.post("/process")
    async def process(request: Request):
        try:
            form = await request.form()
        except Exception as exc:
            return _fail(service, 400, f"无法解析 multipart 表单（{exc.__class__.__name__}）。")
        method_id = form.get("method_id")
        if not isinstance(method_id, str) or not method_id:
            return _fail(service, 400, "缺少 method_id 字段。")
        if method_id not in S.METHOD_IDS:
            return _fail(service, 400,
                         f"未知的方法 ID：{method_id}。可用：" + "、".join(S.METHOD_IDS))
        upload = form.get("audio")
        if upload is None or not hasattr(upload, "read"):
            return _fail(service, 400, "请上传音频文件（multipart 字段名应为 audio）。")
        try:
            payload = await upload.read()
            params = service.validate_parameters(method_id, form.get("parameters"))
            x, meta = service.decode_audio(payload, getattr(upload, "filename", None))
            result = service.run_job(method_id, x, params, meta, _base_url(request))
        except PipelineError as exc:
            return _fail(service, exc.status, str(exc))
        except JobTimeout as exc:
            return _fail(service, 504,
                         f"处理超时（上限 {service.limits.job_timeout_s:g} s），停在阶段 "
                         f"{exc.stage}。请缩短音频后重试。")
        except Exception as exc:
            # A model fault must never take the process down or leak a traceback.
            return _fail(service, 500, f"服务内部错误：{exc.__class__.__name__}: {exc}")
        response = JSONResponse({"message": result["message"], "artifacts": result["artifacts"]})
        response.headers["X-Pipeline"] = result["report"]["pipeline_mode"]
        response.headers["X-Task-Id"] = result["task_id"]
        return response

    @app.get("/files/{task_id}/{filename}")
    async def fetch(task_id: str, filename: str):
        if not TASK_ID_RE.fullmatch(task_id) or not SAFE_NAME_RE.fullmatch(filename):
            return _fail(service, 404, "结果文件地址无效。")
        root = (service.dir / task_id).resolve()
        path = (root / filename).resolve()
        if not str(path).startswith(str(root) + os.sep) or not path.is_file():
            return _fail(service, 404,
                         "结果文件不存在或已被清理（默认保留 "
                         f"{service.limits.ttl_s / 60:g} 分钟）。")
        suffix = path.suffix.lower()
        media = {".wav": "audio/wav", ".json": "application/json"}.get(suffix, "text/plain")
        return FileResponse(path, media_type=media, filename=filename,
                            content_disposition_type="inline")

    return app
