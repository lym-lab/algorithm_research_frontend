import asyncio
import os
import re
import signal
import time
from pathlib import Path

import soundfile as sf

from . import config

PRESETS = {
    "smooth21": {"mode": "smooth", "kernel": 21, "scale1": 1.1, "scale2": 2.8},
    "smooth": {"mode": "smooth", "kernel": 21, "scale1": 1.1, "scale2": 2.8},
    "global": {"mode": "global", "kernel": 21, "scale1": 1.2, "scale2": 2.9},
    "token": {"mode": "token", "kernel": 21, "scale1": 0.1, "scale2": 1.3},
}
VALID_PRESETS = tuple(PRESETS)


class InferenceError(RuntimeError):
    pass


class InferenceTimeout(InferenceError):
    pass


class InferenceCancelled(InferenceError):
    pass


def effective_config(parameters: dict) -> dict:
    preset = parameters["projection_preset"]
    config_values = dict(PRESETS[preset])
    if parameters.get("intelligibility_cfg_rate") is not None:
        config_values["scale1"] = parameters["intelligibility_cfg_rate"]
    if parameters.get("similarity_cfg_rate") is not None:
        config_values["scale2"] = parameters["similarity_cfg_rate"]
    return {
        "preset": preset,
        "projection_mode": config_values["mode"],
        "smooth_kernel": config_values["kernel"],
        "scale1": config_values["scale1"],
        "scale2": config_values["scale2"],
        "diffusion_steps": parameters["diffusion_steps"],
    }


def _log_tail(path: Path, limit: int = 4000) -> str:
    try:
        with path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - limit))
            return handle.read().decode("utf-8", errors="replace")
    except OSError:
        return ""


async def _terminate(process: asyncio.subprocess.Process) -> None:
    if process.returncode is not None:
        return
    try:
        os.killpg(os.getpgid(process.pid), signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        try:
            process.terminate()
        except ProcessLookupError:
            return
    try:
        await asyncio.wait_for(process.wait(), timeout=10)
    except asyncio.TimeoutError:
        try:
            os.killpg(os.getpgid(process.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            try:
                process.kill()
            except ProcessLookupError:
                return
        await process.wait()


def _failure_message(log_text: str, returncode: int) -> str:
    tail = log_text[-1500:].strip()
    machine = f"{tail}\nreturncode={returncode}".lower()
    if any(
        marker in machine
        for marker in ("out of memory", "cannot allocate memory", "memoryerror", "killed", "returncode=137")
    ):
        return "CPU 内存不足，推理进程被系统终止。请缩短音频或降低扩散步数后重试。"
    if "no such file" in machine or "not found" in machine:
        return f"推理环境缺少文件或命令，请检查服务部署。日志尾部：{tail[-300:]}"
    return f"推理失败（退出码 {returncode}）。日志尾部：{tail[-500:] or '无输出'}"


async def run_inference(job, parameters: dict) -> dict:
    effective = effective_config(parameters)
    output_dir = job.work_dir / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = job.log_path
    log_path.parent.mkdir(parents=True, exist_ok=True)

    environment = os.environ.copy()
    environment.update(
        {
            "PATH": f"{config.VENV_PYTHON.parent}:{environment.get('PATH', '')}",
            "PYTHONUNBUFFERED": "1",
            "OMP_NUM_THREADS": str(config.THREADS),
            "MKL_NUM_THREADS": str(config.THREADS),
            "MALLOC_ARENA_MAX": "2",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_HUB_DISABLE_XET": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "CUDA_VISIBLE_DEVICES": "",
            "SOURCE_AUDIO": str(job.input_path),
            "AR_TARGET_AUDIO": str(config.AR_REFERENCE),
            "OUTPUT_DIR": str(output_dir),
            "PROJECTION_PRESET": parameters["projection_preset"],
            "DIFFUSION_STEPS": str(parameters["diffusion_steps"]),
            "LENGTH_ADJUST": "1.0",
            "TOP_P": "0.9",
            "TEMPERATURE": "1.0",
            "REPETITION_PENALTY": "1.0",
            "COMPILE": "false",
        }
    )
    for env_name, key in (("SCALE1", "intelligibility_cfg_rate"), ("SCALE2", "similarity_cfg_rate")):
        if parameters.get(key) is not None:
            environment[env_name] = str(parameters[key])
        else:
            environment.pop(env_name, None)

    log_handle = log_path.open("ab")
    started = time.monotonic()
    deadline = started + config.JOB_TIMEOUT_SEC
    process = await asyncio.create_subprocess_exec(
        "bash",
        "run.sh",
        cwd=str(config.REPO_DIR),
        env=environment,
        stdout=log_handle,
        stderr=asyncio.subprocess.STDOUT,
        start_new_session=True,
    )
    job.process = process
    try:
        while process.returncode is None:
            if job.cancel_requested:
                await _terminate(process)
                raise InferenceCancelled("任务已取消。")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                await _terminate(process)
                raise InferenceTimeout(
                    f"推理超过 {config.JOB_TIMEOUT_SEC} 秒，已终止。请缩短音频或降低扩散步数。"
                )
            try:
                await asyncio.wait_for(process.wait(), timeout=min(2.0, remaining))
            except asyncio.TimeoutError:
                continue
    finally:
        log_handle.close()
        job.process = None

    log_text = _log_tail(log_path)
    if job.cancel_requested:
        raise InferenceCancelled("任务已取消。")
    if process.returncode != 0:
        raise InferenceError(_failure_message(log_text, process.returncode or -1))

    candidates = sorted(output_dir.glob("*.wav"), key=lambda item: item.stat().st_mtime)
    if not candidates:
        raise InferenceError(f"推理进程结束但没有生成 WAV。日志尾部：{log_text[-500:] or '无输出'}")
    output_path = candidates[-1]
    try:
        info = sf.info(str(output_path))
    except Exception as exc:
        raise InferenceError("生成的 WAV 无法读取，推理结果无效。") from exc
    duration = float(info.frames) / float(info.samplerate)
    if duration <= 0 or duration > config.MAX_OUTPUT_SEC:
        raise InferenceError(f"生成音频时长异常（{duration:.1f} 秒）。")
    if output_path.stat().st_size > 100 * 1024 * 1024:
        raise InferenceError("生成音频文件异常过大。")

    match = re.search(r"Voice conversion completed in ([0-9.]+) seconds", log_text)
    inference_seconds = float(match.group(1)) if match else round(time.monotonic() - started, 2)

    return {
        "output_path": output_path,
        "inference_seconds": round(inference_seconds, 2),
        "wall_seconds": round(time.monotonic() - started, 2),
        "effective": effective,
        "log_tail": log_text,
    }