"""A007 · AudioQR 多比特神经音频水印适配器。

上游：xinghua-qu/AudioQR（IJCAI 2023），本组复现代码与 6,000 步推理权重由组员提供，
放在 A007_DIR（默认仓库内 algorithms/a007_audioqr/；工作区里为 A007-AudioQR-handoff 下目录），
环境变量 A007_SRC 可覆写；权重路径用环境变量 A007_CHECKPOINT 覆写，默认
<A007_DIR>/weights/audioqr-6000-inference.pth。

做法：调用 audioqr_infer.py 命令行（embed / extract），解析其 JSON 输出。
  * 输入音频统一解码成单声道、重采样到 22.05 kHz、16 位 PCM；
  * 50 位载荷字符串由请求参数传入（默认给一组演示比特）；
  * 嵌入后立刻对输出做一次提取自检，算误码率与错位位置；
  * 每次 CLI 调用约 6–8 秒（含 Python 导入），其中嵌入约 1–2 秒、提取 <1 秒（CPU）。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
import torchaudio

from common import ServiceError, artifact, load_audio_any, write_json

SAMPLE_RATE = 22050
SEGMENT_SIZE = 8192          # 0.3715 s，模型按 8192 采样点分块
MESSAGE_SIZE = 50
MAX_SECONDS = 30.0
DEFAULT_BITS = "11010001111100100000000010110010010100011101101010"


def _resolve_a007_dir() -> Path:
    env = os.environ.get("A007_SRC")
    if env:
        p = Path(env)
        if (p / "audioqr_infer.py").exists():
            return p
        raise ServiceError(f"A007_SRC={env} 下找不到 audioqr_infer.py。", status=503)
    root = Path(__file__).resolve().parent.parent
    for cand in (
        root / "a007_audioqr",
        root / "repos" / "a007",
        root / "A007-AudioQR-handoff" / "A007-AudioQR-handoff",
    ):
        if (cand / "audioqr_infer.py").exists():
            return cand
    raise ServiceError(
        "找不到 A007 推理代码（audioqr_infer.py）。请按 README 将 A007 代码放入 algorithms/a007_audioqr/ 或设 A007_SRC。",
        status=503,
    )


def _resolve_checkpoint(a007_dir: Path) -> Path:
    env = os.environ.get("A007_CHECKPOINT")
    p = Path(env) if env else a007_dir / "weights" / "audioqr-6000-inference.pth"
    if not p.exists():
        raise ServiceError(
            f"缺少 A007 推理权重：{p}。请按 README 从网盘下载后放到 weights/ 目录（约 252 MB）。",
            status=503,
        )
    return p


class A007Service:
    """AudioQR：50 位 × 每 8192 采样点一块；提取只读第一块的 50 位。"""

    def __init__(self) -> None:
        self._dir: Optional[Path] = None
        self._ckpt: Optional[Path] = None
        self.device = os.environ.get("A007_DEVICE", "cpu")
        self._python = os.environ.get("A007_PYTHON", sys.executable)

    # ---- 配置 -------------------------------------------------------------------------
    @property
    def a007_dir(self) -> Path:
        if self._dir is None:
            self._dir = _resolve_a007_dir()
        return self._dir

    @property
    def checkpoint(self) -> Path:
        if self._ckpt is None:
            self._ckpt = _resolve_checkpoint(self.a007_dir)
        return self._ckpt

    # ---- 参数 -------------------------------------------------------------------------
    @staticmethod
    def validate(params: Dict[str, Any]) -> Dict[str, Any]:
        mode = str(params.get("mode", "embed")).strip().lower()
        if mode not in ("embed", "extract"):
            raise ServiceError("参数 mode 只能是 embed（写入并自检）或 extract（仅提取）。")
        bits = str(params.get("bits", DEFAULT_BITS)).strip().replace(" ", "")
        if mode == "embed":
            if len(bits) != MESSAGE_SIZE or set(bits) - {"0", "1"}:
                raise ServiceError(f"参数 bits 必须是恰好 {MESSAGE_SIZE} 位、只含 0 和 1 的字符串（当前 {len(bits)} 位）。")
        return {"mode": mode, "bits": bits}

    # ---- 音频准备 ----------------------------------------------------------------------
    @staticmethod
    def _prepare_wav(audio_path: Path, out_wav: Path) -> Tuple[Dict[str, Any], bool]:
        wav, sr = load_audio_any(audio_path)
        secs = wav.shape[-1] / sr
        truncated = False
        if secs > MAX_SECONDS:
            wav = wav[:, : int(sr * MAX_SECONDS)]
            truncated = True
        if sr != SAMPLE_RATE:
            wav = torchaudio.functional.resample(wav, int(sr), SAMPLE_RATE)
        pcm = (wav.clamp(-1.0, 1.0) * 32767.0).round().to(torch.int16).squeeze(0).numpy()
        if pcm.size < SEGMENT_SIZE:
            raise ServiceError(
                f"音频太短：至少需要 {SEGMENT_SIZE} 个采样点（22.05 kHz 下约 {SEGMENT_SIZE / SAMPLE_RATE:.2f} 秒），当前 {pcm.size} 点。"
            )
        sf.write(str(out_wav), pcm, SAMPLE_RATE, subtype="PCM_16")
        info = {
            "sample_rate_in": int(sr),
            "seconds_in": round(secs, 3),
            "seconds_used": round(pcm.size / SAMPLE_RATE, 3),
            "samples_used": int(pcm.size),
            "full_blocks": int(pcm.size // SEGMENT_SIZE),
            "truncated_to_max": truncated,
        }
        return info, truncated

    # ---- CLI ---------------------------------------------------------------------------
    def _run_cli(self, action: str, in_wav: Path, out_wav: Optional[Path] = None,
                 bits: Optional[str] = None) -> Dict[str, Any]:
        cmd: List[str] = [
            self._python, "-W", "ignore", str(self.a007_dir / "audioqr_infer.py"),
            "--checkpoint", str(self.checkpoint), "--device", self.device, action, str(in_wav),
        ]
        if action == "embed":
            if out_wav is None or bits is None:
                raise ServiceError("内部错误：embed 需要输出路径与 bits。", status=500)
            cmd += [str(out_wav), "--bits", bits]
        try:
            proc = subprocess.run(cmd, cwd=str(self.a007_dir), capture_output=True,
                                  text=True, encoding="utf-8", errors="replace", timeout=240)
        except subprocess.TimeoutExpired:
            raise ServiceError("A007 推理超时（超过 240 秒），请缩短音频后重试。", status=504)
        if proc.returncode != 0:
            raw = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip().splitlines()[-4:]
            raise ServiceError(
                f"A007 推理失败（退出码 {proc.returncode}，python={self._python}）：" + " | ".join(t.strip() for t in raw)[:400],
                status=500,
            )
        lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
        for ln in reversed(lines):
            try:
                obj = json.loads(ln)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and obj.get("action") == action:
                return obj
        raise ServiceError("A007 推理没有返回可解析的结果。", status=500)

    # ---- 主流程 ------------------------------------------------------------------------
    def process(self, *, audio_path: Path, original_name: str, params: Dict[str, Any],
                run_dir: Path) -> Dict[str, Any]:
        cfg = self.validate(params)
        t0 = time.time()
        self.a007_dir; self.checkpoint  # 尽早暴露缺代码/缺权重

        src_wav = run_dir / "input_22k.wav"
        info, _trunc = self._prepare_wav(audio_path, src_wav)

        artifacts: List[Dict[str, str]] = []
        timing: Dict[str, float] = {}
        if cfg["mode"] == "embed":
            marked = run_dir / "marked.wav"
            t1 = time.time()
            emb = self._run_cli("embed", src_wav, marked, cfg["bits"])
            timing["embed_cli_s"] = round(time.time() - t1, 2)
            t2 = time.time()
            ext = self._run_cli("extract", marked)
            timing["extract_cli_s"] = round(time.time() - t2, 2)
            sub, got = cfg["bits"], str(ext.get("bits", ""))
            wrong = [i for i, (a, b) in enumerate(zip(sub, got)) if a != b]
            ber = len(wrong) / MESSAGE_SIZE if len(got) == MESSAGE_SIZE else None
            result = {
                "bits_submitted": sub,
                "bits_extracted": got,
                "correct_bits": MESSAGE_SIZE - len(wrong),
                "wrong_bits": len(wrong),
                "wrong_positions": wrong,
                "bit_error_rate": round(ber, 4) if ber is not None else None,
                "bit_error_percent": round(ber * 100, 2) if ber is not None else None,
            }
            report: Dict[str, Any] = {
                "method": "AudioQR (IJCAI 2023) · 50-bit neural audio watermark",
                "device": self.device,
                "parameters": {"mode": "embed", "bits": sub},
                "input": {"filename": original_name, **info},
                "result": {"embedded_blocks": int(emb.get("embedded_blocks", 0)), **result},
                "timing": {**timing, "total_seconds": round(time.time() - t0, 2)},
                "note": "提取只读第一个完整块（8192 采样点 ≈ 0.37 秒）的 50 位；更长的音频每个完整块写入同一组比特。误码率≠整串恢复，请以 wrong_positions 标出的错位为准。",
            }
            report_path = run_dir / "report.json"
            write_json(report_path, report)
            artifacts = [
                artifact("audio", "带水印音频（22.05 kHz 单声道 WAV）", marked),
                artifact("json", "写入与提取自检报告", report_path),
            ]
            message = (
                f"写入完成：共 {report['result']['embedded_blocks']} 个完整块写入同一组 50 位；"
                f"对保存后的音频重新提取，第一块读对 {result['correct_bits']}/50 位，"
                f"误码率 {result['bit_error_percent']}%。"
            )
            return {"message": message, "artifacts": artifacts}

        # extract 模式
        t1 = time.time()
        ext = self._run_cli("extract", src_wav)
        timing["extract_cli_s"] = round(time.time() - t1, 2)
        bits_got = str(ext.get("bits", ""))
        report = {
            "method": "AudioQR (IJCAI 2023) · 50-bit neural audio watermark",
            "device": self.device,
            "parameters": {"mode": "extract"},
            "input": {"filename": original_name, **info},
            "result": {"block": int(ext.get("block", 0)), "bits_extracted": bits_got},
            "timing": {**timing, "total_seconds": round(time.time() - t0, 2)},
            "note": "仅读取第一个完整块（8192 采样点 ≈ 0.37 秒）的 50 位；无法判断音频是否经本方法写入。",
        }
        report_path = run_dir / "report.json"
        write_json(report_path, report)
        artifacts = [artifact("json", "提取报告", report_path)]
        return {
            "message": f"提取完成：第一块 50 位为 {bits_got}（只反映第一块信号，不能证明音频是否带水印）。",
            "artifacts": artifacts,
        }
