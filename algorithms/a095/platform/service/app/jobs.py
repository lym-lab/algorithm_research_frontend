import asyncio
import json
import shutil
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from . import config, inference, metrics


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class Job:
    id: str
    created_at: float
    source_filename: str
    parameters: dict
    input_path: Path
    work_dir: Path
    log_path: Path
    status: str = "queued"
    phase: str = "queued"
    error: str | None = None
    started_at: float | None = None
    finished_at: float | None = None
    queue_seconds: float | None = None
    inference_seconds: float | None = None
    metrics_seconds: float | None = None
    cancel_requested: bool = False
    process: asyncio.subprocess.Process | None = None
    done: asyncio.Event | None = field(default=None, repr=False)
    audio_result: str | None = None
    metrics_result: str | None = None
    metrics: dict | None = None
    effective: dict | None = None


class JobStore:
    def __init__(self) -> None:
        self.jobs: dict[str, Job] = {}
        self.queue: asyncio.Queue[Job] = asyncio.Queue(maxsize=config.MAX_QUEUE)
        self._workers: list[asyncio.Task] = []
        self._cleanup_task: asyncio.Task | None = None
        self._stopping = False

    async def start(self) -> None:
        config.ensure_dirs()
        await asyncio.to_thread(self._cleanup_old)
        for index in range(config.WORKERS):
            self._workers.append(asyncio.create_task(self._worker(index), name=f"a095-worker-{index}"))
        self._cleanup_task = asyncio.create_task(self._cleanup_loop(), name="a095-cleanup")

    async def stop(self) -> None:
        self._stopping = True
        for task in self._workers:
            task.cancel()
        if self._cleanup_task:
            self._cleanup_task.cancel()
        running = [job for job in self.jobs.values() if job.process is not None]
        for job in running:
            await inference._terminate(job.process)
        await asyncio.gather(*self._workers, return_exceptions=True)
        if self._cleanup_task:
            await asyncio.gather(self._cleanup_task, return_exceptions=True)

    def create_job(self, source_filename: str, parameters: dict, uploaded_path: Path) -> Job:
        job_id = uuid.uuid4().hex[:12]
        work_dir = config.JOB_DIR / job_id
        work_dir.mkdir(parents=True, exist_ok=False)
        input_path = work_dir / "input.wav"
        shutil.move(str(uploaded_path), input_path)
        log_path = work_dir / "inference.log"
        log_path.touch()
        job = Job(
            id=job_id,
            created_at=time.time(),
            source_filename=source_filename,
            parameters=parameters,
            input_path=input_path,
            work_dir=work_dir,
            log_path=log_path,
            done=asyncio.Event(),
        )
        self.jobs[job.id] = job
        self._trim_registry()
        self._persist(job)
        return job

    def submit(self, job: Job) -> bool:
        try:
            self.queue.put_nowait(job)
            return True
        except asyncio.QueueFull:
            return False

    async def cancel(self, job: Job) -> None:
        job.cancel_requested = True
        if job.process is not None:
            await inference._terminate(job.process)
        if job.status == "queued":
            self._finish(job, "cancelled", "任务已取消。")

    def snapshot(self, job: Job, include_log: bool = False) -> dict:
        now = time.time()
        data = {
            "job_id": job.id,
            "status": job.status,
            "phase": job.phase,
            "source_filename": job.source_filename,
            "parameters": job.parameters,
            "created_at": _now_iso() if not job.created_at else datetime.fromtimestamp(
                job.created_at, timezone.utc
            ).isoformat(timespec="seconds"),
            "queue_seconds": round(job.queue_seconds, 2) if job.queue_seconds is not None else None,
            "inference_seconds": job.inference_seconds,
            "metrics_seconds": job.metrics_seconds,
            "elapsed_seconds": round((job.finished_at or now) - job.created_at, 2),
            "error": job.error,
            "effective_config": job.effective,
            "audio_ready": job.audio_result is not None,
            "metrics_ready": job.metrics_result is not None,
        }
        if job.metrics:
            data["speaker_similarity"] = job.metrics.get("speaker_similarity")
            data["audio"] = job.metrics.get("audio")
            data["timing"] = job.metrics.get("timing")
        if include_log:
            data["log_tail"] = self._log_tail(job)
        return data

    def queue_state(self) -> dict:
        running = sum(1 for job in self.jobs.values() if job.status == "running")
        return {
            "waiting": self.queue.qsize(),
            "running": running,
            "max_queue": config.MAX_QUEUE,
            "workers": config.WORKERS,
        }

    async def _worker(self, index: int) -> None:
        while not self._stopping:
            job = await self.queue.get()
            try:
                if job.cancel_requested:
                    self._finish(job, "cancelled", "任务已取消。")
                    continue
                await self._run(job)
            except asyncio.CancelledError:
                if job.process is not None:
                    await inference._terminate(job.process)
                self._finish(job, "cancelled", "服务停止，任务已取消。")
                raise
            except Exception as exc:
                self._finish(job, "failed", f"服务内部错误：{exc}")
            finally:
                self.queue.task_done()

    async def _run(self, job: Job) -> None:
        job.status = "running"
        job.phase = "inference"
        job.started_at = time.time()
        job.queue_seconds = job.started_at - job.created_at
        self._persist(job)
        try:
            info = await inference.run_inference(job, job.parameters)
            job.effective = info["effective"]
            job.inference_seconds = info["inference_seconds"]
            if job.cancel_requested:
                raise inference.InferenceCancelled("任务已取消。")

            result_dir = config.RESULT_DIR / job.id
            result_dir.mkdir(parents=True, exist_ok=True)
            audio_path = result_dir / "anonymized.wav"
            shutil.copy2(info["output_path"], audio_path)
            job.audio_result = audio_path.name

            job.phase = "metrics"
            self._persist(job)
            timing = {
                "queue_seconds": job.queue_seconds or 0.0,
                "inference_seconds": job.inference_seconds,
                "total_seconds": time.time() - job.created_at,
            }
            job.metrics = await metrics.compute_metrics(
                job, job.parameters, job.effective, audio_path, timing
            )
            job.metrics_seconds = job.metrics["timing"]["metrics_seconds"]
            metrics_path = result_dir / "metrics.json"
            metrics_path.write_text(
                json.dumps(job.metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            job.metrics_result = metrics_path.name
            job.phase = "done"
            self._finish(job, "succeeded")
        except inference.InferenceCancelled as exc:
            self._finish(job, "cancelled", str(exc))
        except inference.InferenceTimeout as exc:
            self._finish(job, "timed_out", str(exc))
        except inference.InferenceError as exc:
            self._finish(job, "failed", str(exc))
        except Exception as exc:
            self._finish(job, "failed", f"推理服务异常：{exc}")

    def _finish(self, job: Job, status: str, error: str | None = None) -> None:
        if job.status in {"succeeded", "failed", "timed_out", "cancelled"} and job.finished_at:
            return
        job.status = status
        job.error = error
        if status != "succeeded":
            job.phase = "done"
        job.finished_at = time.time()
        self._persist(job)
        if job.done is not None:
            job.done.set()

    def _persist(self, job: Job) -> None:
        payload = {
            "job_id": job.id,
            "status": job.status,
            "phase": job.phase,
            "source_filename": job.source_filename,
            "parameters": job.parameters,
            "effective_config": job.effective,
            "error": job.error,
            "created_at": datetime.fromtimestamp(job.created_at, timezone.utc).isoformat(timespec="seconds"),
            "started_at": datetime.fromtimestamp(job.started_at, timezone.utc).isoformat(timespec="seconds")
            if job.started_at
            else None,
            "finished_at": datetime.fromtimestamp(job.finished_at, timezone.utc).isoformat(timespec="seconds")
            if job.finished_at
            else None,
            "queue_seconds": job.queue_seconds,
            "inference_seconds": job.inference_seconds,
            "metrics_seconds": job.metrics_seconds,
            "audio_result": job.audio_result,
            "metrics_result": job.metrics_result,
        }
        try:
            (job.work_dir / "job.json").write_text(
                json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
        except OSError:
            pass

    def _log_tail(self, job: Job, limit: int = 2000) -> str:
        try:
            return inference._log_tail(job.log_path, limit)
        except Exception:
            return ""

    def discard(self, job: Job) -> None:
        self.jobs.pop(job.id, None)
        shutil.rmtree(job.work_dir, ignore_errors=True)
        shutil.rmtree(config.RESULT_DIR / job.id, ignore_errors=True)

    def _trim_registry(self, limit: int = 200) -> None:
        if len(self.jobs) <= limit:
            return
        finished = sorted(
            (job for job in self.jobs.values() if job.finished_at),
            key=lambda item: item.finished_at or 0,
        )
        for job in finished[: len(self.jobs) - limit]:
            self.jobs.pop(job.id, None)

    def _cleanup_old(self) -> None:
        cutoff = time.time() - config.RETAIN_HOURS * 3600
        active = {job.id for job in self.jobs.values() if not job.finished_at}
        for base in (config.JOB_DIR, config.RESULT_DIR):
            if not base.exists():
                continue
            for path in base.iterdir():
                if not path.is_dir() or path.name in active:
                    continue
                try:
                    if path.stat().st_mtime < cutoff:
                        shutil.rmtree(path, ignore_errors=True)
                except OSError:
                    continue
        for path in config.TMP_DIR.glob("*"):
            try:
                if path.stat().st_mtime < cutoff:
                    shutil.rmtree(path, ignore_errors=True) if path.is_dir() else path.unlink(missing_ok=True)
            except OSError:
                continue

    async def _cleanup_loop(self) -> None:
        while True:
            await asyncio.sleep(3600)
            try:
                await asyncio.to_thread(self._cleanup_old)
            except Exception:
                continue