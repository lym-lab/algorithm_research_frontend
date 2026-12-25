"""HTTP adapter exposing SyncBreaker via the algorithm_research_frontend contract."""
from email import policy
from email.parser import BytesParser
import argparse
import json
import mimetypes
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

METHOD_ID = "group_t003_syncbreaker"
VALID_MODES = {"joint", "caf"}
VALID_STRENGTHS = {"light", "balanced", "full", "compare"}
VALID_AUDIO_MODES = {"round5", "dual_8khz", "anti_clip", "spectral_mask"}
ARM_LABELS = {"clean": "未保护合成视频", "light": "轻度 50% 合成视频", "balanced": "均衡 75% 合成视频",
              "full": "完整 100% 合成视频", "caf": "仅语音保护合成视频"}
IMG_LABELS = {"light": "轻度 50% 保护人像", "balanced": "均衡 75% 保护人像", "full": "完整 100% 保护人像"}
JOB_LOCK = threading.Lock()
JOB_ID_RE = re.compile(r"^[0-9a-f]{12}$")


def parse_multipart(headers, body: bytes):
    content_type = headers.get("Content-Type", "")
    if "multipart/form-data" not in content_type.lower():
        raise ValueError("请求须使用 multipart/form-data 格式。")
    raw = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1") + body
    msg = BytesParser(policy=policy.default).parsebytes(raw)
    if not msg.is_multipart():
        raise ValueError("无法解析 multipart 表单。")
    fields, files = {}, {}
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if not name:
            continue
        payload = part.get_payload(decode=True) or b""
        filename = part.get_filename()
        if filename is not None:
            files[name] = (Path(filename).name, payload)
        else:
            fields[name] = payload.decode("utf-8", errors="replace")
    return fields, files


def parse_and_validate(fields: dict, files: dict):
    mid = (fields.get("method_id") or METHOD_ID).strip()
    if mid != METHOD_ID:
        raise ValueError(f"不支持的 method_id：{mid}")
    try:
        params = json.loads(fields.get("parameters") or "{}")
    except json.JSONDecodeError as exc:
        raise ValueError("parameters 不是合法 JSON。") from exc
    if not isinstance(params, dict):
        raise ValueError("parameters 必须为 JSON 对象。")
    mode = str(params.get("mode", "joint"))
    strength = str(params.get("strength", "full"))
    audio_mode = str(params.get("audio_mode", "round5"))
    if mode not in VALID_MODES:
        raise ValueError(f"无效保护模式：{mode}")
    if strength not in VALID_STRENGTHS:
        raise ValueError(f"无效人像档位：{strength}")
    if audio_mode not in VALID_AUDIO_MODES:
        raise ValueError(f"无效语音保护策略：{audio_mode}")
    if mode == "joint" and audio_mode != "round5" and strength != "full":
        raise ValueError("拓展语音策略在双流联合模式下仅支持完整 100% 人像档位（full）；如需调整轻度/均衡/三档对照，请将语音策略设为 round5。")
    if "portrait" not in files or not files["portrait"][1]:
        raise ValueError("请上传原始人像照片（portrait）。")
    if "audio" not in files or not files["audio"][1]:
        raise ValueError("请上传驱动语音音频（audio）。")
    if len(files["portrait"][1]) > 20 * 1024 * 1024:
        raise ValueError("人像照片不能超过 20 MB。")
    if len(files["audio"][1]) > 30 * 1024 * 1024:
        raise ValueError("驱动语音不能超过 30 MB。")
    head = files["portrait"][1][:16]
    is_img = (head.startswith(b"\x89PNG\r\n\x1a\n") or head.startswith(b"\xff\xd8\xff")
              or (len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WEBP"))
    if not is_img:
        raise ValueError("人像文件格式无效或已损坏，请上传 PNG、JPEG 或 WEBP 图片。")
    return {"mode": mode, "strength": strength, "audio_mode": audio_mode}


def cleanup_expired_jobs(jobs_root: Path, ttl_hours: float):
    if ttl_hours <= 0 or not jobs_root.is_dir():
        return
    cutoff = time.time() - ttl_hours * 3600.0
    for child in jobs_root.iterdir():
        if child.is_dir() and JOB_ID_RE.match(child.name):
            try:
                if child.stat().st_mtime < cutoff:
                    shutil.rmtree(child, ignore_errors=True)
            except OSError:
                pass


def resolve_syncbreaker_root(cli_root: str) -> Path:
    candidates = [cli_root, os.environ.get("SYNCBREAKER_ROOT", ""),
                  str(Path(__file__).resolve().parents[3] / "SyncBreaker")]
    for cand in candidates:
        if cand and (Path(cand) / "service/inference.py").is_file():
            return Path(cand).resolve()
    return Path(cli_root or os.environ.get("SYNCBREAKER_ROOT", "SyncBreaker")).resolve()


def _run_checked(cmd, cwd: Path, env: dict, log_path=None):
    proc = subprocess.run(cmd, cwd=str(cwd), env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        if log_path is not None:
            log_path.write_text(f"CMD: {cmd}\nRC: {proc.returncode}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}\n", encoding="utf-8")
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()
        msg = tail[-1] if tail else f"进程退出码 {proc.returncode}"
        raise RuntimeError(msg[:300])


def _read_rejected_reason(job_dir: Path) -> str:
    st_path = job_dir / "status.json"
    if not st_path.is_file():
        return ""
    try:
        st = json.loads(st_path.read_text(encoding="utf-8"))
        if st.get("state") == "rejected" and st.get("problems"):
            return str(st["problems"][0])
    except (OSError, json.JSONDecodeError):
        pass
    return ""


def _to_pcm16_wav(src: Path, dst: Path, cwd: Path, env: dict, log_path=None):
    _run_checked(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(src),
                  "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(dst)], cwd, env, log_path=log_path)


def run_syncbreaker_job(sb_root: Path, py_bin: str, job_dir: Path, params: dict, portrait_bytes: bytes, audio_bytes: bytes):
    if not (sb_root / "service/inference.py").is_file():
        raise RuntimeError(f"未找到 SyncBreaker 主仓库（SYNCBREAKER_ROOT={sb_root}），请先克隆并运行 setup_cloud.sh。")
    if not (sb_root / "assets/pretrained_models/hallo/net.pth").is_file():
        raise RuntimeError("未检测到预训练权重 assets/pretrained_models/hallo/net.pth，请先完成权重下载或解压。")
    base_env = os.environ.copy()
    base_env["SYNCBREAKER_RUNTIME_ROOT"] = str(sb_root)
    upstream = sb_root / "vendor/hallo"
    full_pp = os.pathsep.join([str(sb_root / "service"), str(sb_root), str(upstream), str(sb_root / "vendor/syncnet_python")])
    render_pp = os.pathsep.join([str(sb_root / "service"), str(upstream)])
    exports = job_dir / "exports"
    exports.mkdir(parents=True, exist_ok=True)
    (job_dir / "image").write_bytes(portrait_bytes)
    (job_dir / "audio.wav").write_bytes(audio_bytes)
    mode, strength, audio_mode = params["mode"], params["strength"], params["audio_mode"]

    if audio_mode == "round5":
        (job_dir / "selection.json").write_text(json.dumps({"mode": mode, "level": strength}), encoding="utf-8")
        for phase in ("optimize", "render", "score"):
            phase_env = dict(base_env, PYTHONPATH=render_pp if phase == "render" else full_pp)
            if phase == "score":
                phase_env["CUDA_VISIBLE_DEVICES"] = ""
            cwd = upstream if (phase == "render" and upstream.is_dir()) else sb_root
            try:
                _run_checked([py_bin, "-u", str(sb_root / "service/inference.py"), phase, str(job_dir)],
                             cwd, phase_env, log_path=job_dir / "error.log")
            except RuntimeError:
                reason = _read_rejected_reason(job_dir)
                if reason:
                    raise ValueError(reason)
                raise
        arms = ["caf"] if mode == "caf" else (["light", "balanced", "full"] if strength == "compare" else [strength])
        artifacts = []
        for arm in arms:
            if (exports / f"{arm}.png").is_file():
                artifacts.append(("image", IMG_LABELS.get(arm, f"{arm} 保护人像"), f"{arm}.png", exports / f"{arm}.png"))
        if (exports / "protected.wav").is_file():
            artifacts.append(("audio", "第五轮受保护语音（16 kHz）", "protected.wav", exports / "protected.wav"))
        for arm in ["clean", *arms]:
            if (exports / f"{arm}.mp4").is_file():
                artifacts.append(("video", ARM_LABELS.get(arm, arm), f"{arm}.mp4", exports / f"{arm}.mp4"))
        if (exports / "metrics.json").is_file():
            artifacts.append(("json", "客观指标评测报告（Sync / PESQ / SSIM）", "metrics.json", exports / "metrics.json"))
        return artifacts, "已完成 SyncBreaker 第五轮主动保护、Hallo 80 帧合成与客观指标评测。"

    env = dict(base_env, PYTHONPATH=full_pp)
    if mode == "caf":
        img_chk = ("import sys; from PIL import Image; "
                   "im = Image.open(sys.argv[1]); w, h = im.size; im.verify(); "
                   "assert max(w, h) <= 8192, 'REJECT:图片最长边须在 8192 像素以内。'")
        try:
            _run_checked([py_bin, "-c", img_chk, str(job_dir / "image")], sb_root, env, log_path=job_dir / "error.log")
        except RuntimeError as exc:
            if "REJECT:" in str(exc):
                raise ValueError(str(exc).split("REJECT:", 1)[1].strip()) from exc
            raise ValueError("无法解码上传的人像图片，请检查图片是否损坏。") from exc
        conv = job_dir / "input_16k.wav"
        try:
            _run_checked(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(job_dir / "audio.wav"),
                          "-ac", "1", "-ar", "16000", "-t", "3.25", "-c:a", "pcm_f32le", str(conv)],
                         sb_root, env, log_path=job_dir / "error.log")
        except RuntimeError as exc:
            raise ValueError("无法解码上传的音频文件，请使用 WAV、MP3、M4A、FLAC 或 OGG 格式。") from exc
        raw_out = job_dir / f"raw_{audio_mode}.wav"
        out_wav = exports / f"protected_{audio_mode}.wav"
        code = ("import sys, soundfile as sf; from pathlib import Path; "
                "from syncbreaker.single_sample import _run_fast_audio; "
                "w, sr = sf.read(sys.argv[1], dtype='float32'); "
                "assert sr == 16000 and len(w) >= 51200, 'REJECT:请选择至少 3.2 秒的清晰人声语音。'; "
                "_run_fast_audio(sys.argv[2], Path(sys.argv[3]), w[:51200], Path(sys.argv[4]), 'none')")
        try:
            _run_checked([py_bin, "-c", code, str(conv), audio_mode, str(sb_root / "assets/pretrained_models"), str(raw_out)],
                         sb_root, env, log_path=job_dir / "error.log")
        except RuntimeError as exc:
            if "REJECT:" in str(exc):
                raise ValueError(str(exc).split("REJECT:", 1)[1].strip()) from exc
            raise
        _to_pcm16_wav(raw_out, out_wav, sb_root, env, log_path=job_dir / "error.log")
        meta = exports / "run_info.json"
        meta.write_text(json.dumps({"mode": mode, "audio_mode": audio_mode, "output_wav": out_wav.name}, ensure_ascii=False, indent=2), encoding="utf-8")
        return [("audio", f"受保护语音（{audio_mode}）", out_wav.name, out_wav), ("json", "运行参数记录", meta.name, meta)], f"已完成纯语音拓展保护（{audio_mode}）。"

    cli_out = job_dir / "cli_out"
    _run_checked([py_bin, "-m", "syncbreaker.cli", "optimize", "--config", str(sb_root / "configs/round5_16of16.json"),
                  "--image", str(job_dir / "image"), "--audio", str(job_dir / "audio.wav"),
                  "--output", str(cli_out), "--audio-mode", audio_mode], sb_root, env, log_path=job_dir / "error.log")
    mapping = [("image", "受保护人像", "protected_portrait.png", cli_out / "protected_portrait.png"),
               ("audio", f"受保护语音（{audio_mode}）", "protected_audio.wav", cli_out / "caf/audio.wav"),
               ("video", "未保护合成视频", "clean.mp4", cli_out / "generated/clean/video.mp4"),
               ("video", "联合保护合成视频", "joint.mp4", cli_out / "generated/joint/video.mp4"),
               ("json", "评测指标汇总", "summary_metrics.json", cli_out / "summary_metrics.json")]
    artifacts = []
    for kind, label, fname, src in mapping:
        if src.is_file():
            dst = exports / fname
            if kind == "audio":
                _to_pcm16_wav(src, dst, sb_root, env, log_path=job_dir / "error.log")
            else:
                shutil.copy2(src, dst)
            artifacts.append((kind, label, fname, dst))
    return artifacts, f"已完成联合保护与拓展语音模式（{audio_mode}）合成评测。"


def make_handler(sb_root: Path, py_bin: str, jobs_root: Path, ttl_hours: float):
    class Handler(BaseHTTPRequestHandler):
        def _cors(self):
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")

        def _json(self, code: int, obj: dict):
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code); self._cors()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw))); self.end_headers(); self.wfile.write(raw)

        def do_OPTIONS(self):
            self.send_response(204); self._cors(); self.end_headers()

        def do_GET(self):
            path = unquote(urlsplit(self.path).path)
            if path == "/health":
                ready = (sb_root / "service/inference.py").is_file() and (sb_root / "assets/pretrained_models/hallo/net.pth").is_file()
                return self._json(200, {"ok": True, "method_id": METHOD_ID, "weights_ready": ready})
            parts = [p for p in path.split("/") if p]
            if len(parts) == 3 and parts[0] == "files" and JOB_ID_RE.match(parts[1]):
                target = (jobs_root / parts[1] / "exports" / Path(parts[2]).name).resolve()
                base = (jobs_root / parts[1] / "exports").resolve()
                if base in target.parents and target.is_file():
                    ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
                    data = target.read_bytes()
                    self.send_response(200); self._cors()
                    self.send_header("Content-Type", ctype)
                    self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)
                    return
            self._json(404, {"error": "未找到请求的资源。"})

        def do_POST(self):
            if urlsplit(self.path).path != "/process":
                return self._json(404, {"error": "接口路径应为 POST /process。"})
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                return self._json(400, {"error": "Content-Length 请求头格式无效。"})
            if length <= 0 or length > 60 * 1024 * 1024:
                return self._json(413, {"error": "请求体积超出 60 MB 限制或为空。"})
            try:
                fields, files = parse_multipart(self.headers, self.rfile.read(length))
                params = parse_and_validate(fields, files)
            except ValueError as exc:
                return self._json(422, {"error": str(exc)})
            cleanup_expired_jobs(jobs_root, ttl_hours)
            job_id = uuid.uuid4().hex[:12]
            job_dir = jobs_root / job_id
            job_dir.mkdir(parents=True, exist_ok=True)
            try:
                with JOB_LOCK:
                    items, msg = run_syncbreaker_job(sb_root, py_bin, job_dir, params, files["portrait"][1], files["audio"][1])
                artifacts = [{"kind": k, "label": lbl, "filename": fn, "url": f"/files/{job_id}/{fn}"} for k, lbl, fn, _ in items]
                if not artifacts:
                    raise RuntimeError("推理完成但未生成可返回的结果文件。")
                self._json(200, {"message": msg, "artifacts": artifacts})
            except ValueError as exc:
                self._json(422, {"error": str(exc)})
            except RuntimeError as exc:
                self._json(503 if "未找到" in str(exc) or "未检测到" in str(exc) else 500, {"error": str(exc)})
    return Handler


def main():
    ap = argparse.ArgumentParser(description="SyncBreaker HTTP adapter for algorithm_research_frontend")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8025)
    ap.add_argument("--syncbreaker-root", default="")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--jobs-dir", default=str(Path(tempfile.gettempdir()) / "syncbreaker_platform_jobs"))
    ap.add_argument("--ttl-hours", type=float, default=24.0)
    args = ap.parse_args()
    sb_root, jobs_root = resolve_syncbreaker_root(args.syncbreaker_root), Path(args.jobs_dir).resolve()
    jobs_root.mkdir(parents=True, exist_ok=True)
    cleanup_expired_jobs(jobs_root, args.ttl_hours)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(sb_root, args.python, jobs_root, args.ttl_hours))
    print(f"SyncBreaker adapter listening on http://{args.host}:{args.port}/process (root={sb_root})", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
