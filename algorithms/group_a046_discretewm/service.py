"""Synchronous multipart endpoint for the course's shared React frontend."""

from __future__ import annotations

import argparse
from importlib.util import find_spec
import io
import json
import os
import secrets
import tempfile
import threading
import time
from collections import OrderedDict
from pathlib import Path

from flask import Flask, jsonify, request, send_file
from werkzeug.exceptions import BadRequest, HTTPException, RequestEntityTooLarge

from experiments.http_analysis import analyze
from experiments.backends import Lite
from experiments.run import decode_metrics, file_digest_open
from watermark import ModelCheckpointError, ModelContractError, WatermarkPipeline
from watermark.baseline import SAMPLE_RATE, _read_wav
from stage4.sync_qim import search, select, dense_fallback


def sync_report(source, width, strength, mode):
    if width not in (8, 32) or mode not in ("coarse", "dense"):
        raise ValueError("同步研究模式支持 8/32 位与粗细/致密搜索。")
    samples = _read_wav(source)
    if len(samples) > 8 * SAMPLE_RATE:
        raise ValueError("同步搜索研究模式仅支持最长 8 秒音频，请先截取含水印片段。")
    tick = time.perf_counter()
    phases = search(samples, width, strength)
    coarse = select(phases, width, .90)
    report = dense_fallback(samples, width, strength, phases, .90) if mode == "dense" else coarse
    return {**report, "watermark": report["decoded_bits"], "bit_length": width,
            "backend": "baseline", "sync_mode": mode, "threshold": .90,
            "search_ms": (time.perf_counter() - tick) * 1000}

METHOD_ID = "group_a046_discretewm"
UPLOAD_LIMIT = 5 * 1024 * 1024
TRANSPORT_LIMIT = UPLOAD_LIMIT + 1024 * 1024 + 65536
RESULT_LIMIT = 48 * 1024 * 1024
RESULT_TTL = 20 * 60
LOCAL_ORIGINS = (
    "http://127.0.0.1:5173",
    "http://localhost:5173",
    "http://127.0.0.1:4173",
    "http://localhost:4173",
)


def configured_model(role, mode):
    prefix = "A046_SMOKE_CHECKPOINT" if role == "smoke" else "A046_CHECKPOINT"
    checkpoint = os.environ.get(prefix + "_PATH")
    expected = os.environ.get(prefix + "_SHA256", "")
    if not checkpoint or not Path(checkpoint).is_file():
        raise ModelCheckpointError("唐丹霖 权重尚未配置。")
    if not expected or file_digest_open(Path(checkpoint)) != expected.lower():
        raise ModelCheckpointError("唐丹霖 权重 SHA256 尚未核验或不匹配。")
    if role == "formal" and not os.environ.get("A046_MODEL_REVISION"):
        raise ModelCheckpointError("正式模型须提供已审查的源码提交。")
    try:
        model = Lite(checkpoint, mode)
        metadata = model.checkpoint_metadata(role)
    except (ValueError, RuntimeError) as exc:
        raise ModelCheckpointError(f"唐丹霖 权重未通过 {role} 预检。") from exc
    return model, metadata, expected.lower()


def diagnostic_report(model, source, destination, operation, params, role, max_seconds=8):
    label = "唐丹霖 Stage2 研究诊断" if role == "formal" else "唐丹霖 Stage1 工程联调"
    samples = _read_wav(source)
    if len(samples) > max_seconds * SAMPLE_RATE:
        raise ValueError(f"唐丹霖 模型仅支持最长 {max_seconds} 秒音频。")
    seed = params.get("seed", 42)
    if type(seed) is not int:
        raise ValueError("seed 须为整数。")
    if operation == "embed_extract":
        bits = params.get("watermark", "10100101")
        if not isinstance(bits, str) or len(bits) not in (8, 32) or set(bits) - {"0", "1"}:
            raise ValueError("工程联调水印须为 8 或 32 位二进制字符串。")
        metadata = model.embed(source, destination, bits, seed, len(samples))
        result = model.extract(destination, len(bits), seed)
        metrics = decode_metrics(result, bits, len(bits), False, False)
        state = "完整恢复" if metrics["complete_recovery"] else "未完整恢复"
        ber = metrics["loss_missing_as_error"]
        message = f"{label}：{state}；实际提取 {result['watermark']}，BER {ber:.2%}。已生成 WAV 和报告。"
        return {**metadata, **result, **metrics, "expected_bits": bits, "pcm16_verified": True}, message
    width = str(params.get("bit_length", "8"))
    if width not in ("8", "32"):
        raise ValueError("工程联调提取仅支持 8 或 32 位。")
    result = model.extract(source, int(width), seed)
    return result, f"{label}：实际提取 {result['watermark']}，无独立存在性校验。"


class ResultStore:
    """Bounded results shared by the service's worker threads."""

    def __init__(self):
        self._items = OrderedDict()
        self._bytes = 0
        self._lock = threading.Lock()

    def _remove_oldest(self):
        _, (_, files) = self._items.popitem(last=False)
        self._bytes -= sum(len(value) for value in files.values())

    def _expire(self, now):
        while self._items and next(iter(self._items.values()))[0] <= now:
            self._remove_oldest()

    def put(self, files):
        token = secrets.token_urlsafe(20)
        size = sum(len(value) for value in files.values())
        with self._lock:
            now = time.monotonic()
            self._expire(now)
            while self._bytes + size > RESULT_LIMIT and self._items:
                self._remove_oldest()
            self._items[token] = (now + RESULT_TTL, files)
            self._bytes += size
        return token

    def get(self, token, filename):
        with self._lock:
            self._expire(time.monotonic())
            item = self._items.get(token)
            return None if item is None else item[1].get(filename)


def create_app(allowed_origins=None):
    app = Flask(__name__)
    app.config.update(
        MAX_CONTENT_LENGTH=UPLOAD_LIMIT + 65536,
        MAX_FORM_MEMORY_SIZE=131072,
        MAX_FORM_PARTS=8,
    )
    if allowed_origins is None:
        configured = os.environ.get("A046_ALLOWED_ORIGINS", "")
        allowed_origins = LOCAL_ORIGINS + tuple(origin.strip() for origin in configured.split(",") if origin.strip())
    origins = frozenset(allowed_origins)
    store = ResultStore()
    max_workers = int(os.getenv("A046_MAX_WORKERS", "2"))
    model_seconds = int(os.getenv("A046_MODEL_MAX_SECONDS", "8"))
    if not 1 <= max_workers <= 2 or not 1 <= model_seconds <= 8:
        raise ValueError("A046_MAX_WORKERS must be 1–2 and A046_MODEL_MAX_SECONDS 1–8")
    workers = threading.BoundedSemaphore(max_workers)

    @app.after_request
    def cors(response):
        origin = request.headers.get("Origin")
        if origin:
            response.vary.add("Origin")
        if origin in origins:
            response.headers["Access-Control-Allow-Origin"] = origin
            response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
            response.headers["Access-Control-Allow-Headers"] = "Content-Type, Range"
        return response

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(_error):
        return jsonify(error="上传大小超过 5 MiB，或表单字段超出限制。"), 413

    @app.errorhandler(BadRequest)
    def bad_request(_error):
        return jsonify(error="无法解析上传表单。"), 400

    @app.get("/healthz")
    def health():
        checkpoint = os.environ.get("A046_CHECKPOINT_PATH")
        configured = bool(checkpoint and Path(checkpoint).is_file() and find_spec("discretewm_lite") is not None)
        return jsonify(status="ok", method_id=METHOD_ID,
                       backends={"baseline": "available",
                                 "discretewm_lite": "configured_unverified" if configured else "unavailable"})

    @app.get("/api/results/<token>/<filename>")
    def result_file(token, filename):
        data = store.get(token, filename)
        if data is None:
            return jsonify(error="结果不存在或已过期，请重新处理音频。"), 404
        mime = "audio/wav" if filename.endswith(".wav") else "application/json"
        response = send_file(io.BytesIO(data), mimetype=mime, download_name=filename)
        response.headers["Cache-Control"] = "private, no-store"
        return response

    @app.post("/api/process")
    def process():
        if not workers.acquire(blocking=False):
            return jsonify(error="服务正在处理其他请求，请稍后重试。"), 503
        try:
            if request.mimetype != "multipart/form-data":
                return jsonify(error="请求须使用 multipart/form-data。"), 415
            if request.form.get("method_id") != METHOD_ID:
                return jsonify(error="方法 ID 无效。"), 400
            upload = request.files.get("input_file")
            if upload is None:
                return jsonify(error="请选择 WAV 文件。"), 400
            try:
                params = json.loads(request.form.get("parameters", "{}"))
            except json.JSONDecodeError:
                return jsonify(error="无法解析 parameters，请检查 JSON 格式。"), 400
            if not isinstance(params, dict):
                return jsonify(error="parameters 须是 JSON 对象。"), 400
            operation = params.get("operation", "embed_extract")
            if operation not in ("embed_extract", "extract", "robustness", "sync_extract"):
                return jsonify(error="运行模式无效。"), 400
            if "checkpoint_path" in params:
                return jsonify(error="模型权重路径由服务端 A046_CHECKPOINT_PATH 配置。"), 400
            backend = params.get("backend", "baseline")
            if operation in ("robustness", "sync_extract") and backend != "baseline":
                return jsonify(error="失真分析和同步搜索只适用于 DCT-QIM 基线。"), 400
            mode = params.get("position_mode", "fixed")
            if backend not in ("baseline", "discretewm_lite", "discretewm_lite_smoke", "discretewm_lite_diagnostic"):
                return jsonify(error="算法选择无效。"), 400
            if mode not in (("fixed",) if backend == "baseline" else ("fixed", "localized")):
                return jsonify(error="当前算法不支持该位置模式。"), 400
            if operation in ("embed_extract", "robustness"):
                bits = params.get("watermark", "10100101")
                if not isinstance(bits, str) or len(bits) not in (8, 32) or set(bits) - {"0", "1"}:
                    return jsonify(error="水印须为8或32位二进制字符串。"), 400
            else:
                width = str(params.get("bit_length", "8"))
                if width not in ("8", "32"):
                    return jsonify(error="提取水印长度须为8或32位。"), 400
            role = None
            model = None
            diagnostic = backend in ("discretewm_lite_smoke", "discretewm_lite_diagnostic")
            if backend in ("discretewm_lite", "discretewm_lite_smoke", "discretewm_lite_diagnostic"):
                role = "smoke" if backend == "discretewm_lite_smoke" else "formal"
                model, checkpoint_metadata, checkpoint_sha256 = configured_model(role, mode)
            options = {
                "seed": params.get("seed", 42),
                "position_mode": mode,
                "checkpoint_path": model.checkpoint if model else None,
            }
            pipeline = None if diagnostic else WatermarkPipeline(backend, strength=None if role else params.get("strength"))
            source_bytes = upload.stream.read(UPLOAD_LIMIT + 1)
            if len(source_bytes) > UPLOAD_LIMIT:
                return jsonify(error="音频文件不能超过 5 MiB。"), 413
            files = {}
            with tempfile.TemporaryDirectory(prefix="a046-watermark-") as workdir:
                source = Path(workdir) / "source.wav"
                source.write_bytes(source_bytes)
                if role and not diagnostic and len(_read_wav(source)) > model_seconds * SAMPLE_RATE:
                    raise ValueError(f"唐丹霖 模型仅支持最长 {model_seconds} 秒音频。")
                if diagnostic:
                    destination = Path(workdir) / "watermarked.wav"
                    report, message = diagnostic_report(model, source, destination, operation, params, role, model_seconds)
                    if operation == "embed_extract":
                        files["watermarked.wav"] = destination.read_bytes()
                elif operation in ("embed_extract", "robustness"):
                    destination = Path(workdir) / "watermarked.wav"
                    report = pipeline.embed(source, destination, bits, **options)
                    files["watermarked.wav"] = destination.read_bytes()
                    message = "水印已嵌入，重新读取 WAV 校验成功。"
                    if operation == "robustness":
                        analysis, observed = analyze(pipeline, source, destination, Path(workdir), params, options)
                        files["original.wav"] = source_bytes
                        files["distorted.wav"] = observed.read_bytes()
                        report["robustness"] = analysis
                        message = ("失真后成功恢复水印。"
                                   if analysis["metrics"]["complete_recovery"] else "失真后未能恢复完整水印。")
                elif operation == "sync_extract":
                    report = sync_report(source, int(width), pipeline.strength, params.get("sync_mode", "coarse"))
                    result = "已恢复并通过校验" if report["valid"] else "未恢复可信水印"
                    message = f"同步搜索（研究）：{result}，耗时 {report['search_ms']:.1f} ms。"
                else:
                    report = pipeline.extract(source, int(width), **options)
                    if report["valid"] is None:
                        message = "已返回模型预测位串。"
                    elif report["valid"]:
                        message = "已提取水印并通过校验。"
                    else:
                        message = "未提取到通过校验的水印。"
            report.pop("output_path", None)
            if role:
                report.update(checkpoint_role=role, checkpoint_metadata=checkpoint_metadata,
                              checkpoint_sha256=checkpoint_sha256, diagnostic_mode=diagnostic)
                if role == "formal":
                    report["model_revision"] = os.environ["A046_MODEL_REVISION"]
            report["operation"] = operation
            files["report.json"] = (json.dumps(report, ensure_ascii=False, indent=2) + "\n").encode()
            token = store.put(files)
            artifacts = [
                {
                    "kind": "audio" if filename.endswith(".wav") else "json",
                    "label": {"watermarked.wav": "含水印音频", "original.wav": "输入语音",
                              "distorted.wav": "失真后语音", "report.json": "水印校验报告"}[filename],
                    "filename": filename,
                    "url": f"/api/results/{token}/{filename}",
                }
                for filename in files
            ]
            return jsonify(message=message, artifacts=artifacts)
        except (ValueError, NotImplementedError) as problem:
            return jsonify(error=str(problem)), 400
        except (ModelCheckpointError, ImportError) as problem:
            app.logger.warning("DiscreteWM Lite backend unavailable: %s", problem)
            return jsonify(error="DiscreteWM Lite 无法运行：唐丹霖 正式训练权重或模型依赖/接口尚未配置或验证。"), 503
        except ModelContractError:
            app.logger.exception("DiscreteWM Lite backend contract failure")
            return jsonify(error="DiscreteWM Lite 无法运行：唐丹霖 正式训练权重或模型依赖/接口尚未配置或验证。"), 503
        except OSError:
            app.logger.exception("Audio processing I/O failure")
            return jsonify(error="服务无法读写本次音频，请稍后重试。"), 500
        except HTTPException:
            raise
        except Exception:
            app.logger.exception("Unexpected watermark processing failure")
            return jsonify(error="本次语音水印处理失败，请查看服务日志。"), 500
        finally:
            workers.release()

    return app


def main():
    from waitress import serve

    parser = argparse.ArgumentParser(description="启动 A046 语音水印服务")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    print(f"A046 HTTP: http://{args.host}:{args.port}", flush=True)
    serve(create_app(), host=args.host, port=args.port, threads=4, max_request_body_size=TRANSPORT_LIMIT)


if __name__ == "__main__":
    main()
