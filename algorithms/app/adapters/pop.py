"""POP adapter: surrogate-guided adversarial perturbation (no payload).

Runs the perturbation loop from the official `protect.py` against a frozen VITS
surrogate (posterior encoder + decoder; flow/text branches are off the gradient
path) and reports fidelity plus the
surrogate mel-reconstruction loss before/after, which is the objective POP
optimizes.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import torchaudio.functional as AF
from pesq import pesq
from pystoi import stoi

from adapters.base import Adapter, AdapterBusy, AdapterError, MethodInfo
from adapters.audio_io import write_wav
from adapters.gpu_lock import GPU_LOCK

_ROOT = Path(__file__).resolve().parents[2]
POP_ROOT = Path(os.environ.get("POP_ROOT", str(_ROOT / "POP"))).resolve()
OFFICIAL_CHECKPOINT = POP_ROOT / "checkpoints" / "pretrained_ljs.pth"
DEFAULT_WEIGHTS = _ROOT / ".weights" / "neon_vits_ljs.pth.tar"
SURROGATE_WEIGHTS = Path(os.environ.get(
    "POP_CHECKPOINT",
    str(OFFICIAL_CHECKPOINT if OFFICIAL_CHECKPOINT.is_file() else DEFAULT_WEIGHTS),
)).resolve()

if str(POP_ROOT) not in sys.path:
    sys.path.insert(0, str(POP_ROOT))

from pop_surrogate import MODES, SR as POP_SR, get_surrogate, read_mono  # noqa: E402

_LOCK = GPU_LOCK
_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_MAX_SECONDS = 20.0
_MIN_SECONDS = 0.5


def _parse_params(params: Dict[str, Any]) -> Dict[str, Any]:
    try:
        epsilon = float(params.get("epsilon", 8 / 255))
    except (TypeError, ValueError):
        raise AdapterError("epsilon 必须是数字")
    try:
        steps = int(params.get("steps", 200))
    except (TypeError, ValueError):
        raise AdapterError("steps 必须是整数")
    mode = str(params.get("mode") or "POP").strip().upper()
    if mode not in MODES:
        raise AdapterError("mode 只能是 POP（固定首段补丁）或 ESP（整段扰动）")
    if not 0.001 <= epsilon <= 0.1:
        raise AdapterError("epsilon 需在 0.001–0.1 之间（论文默认 8/255≈0.0314）")
    if not 10 <= steps <= 1000:
        raise AdapterError("steps 需在 10–1000 之间")
    return {"epsilon": epsilon, "steps": steps, "mode": mode}


def _quality(ref: np.ndarray, prot: np.ndarray) -> Dict[str, Any]:
    n = min(len(ref), len(prot))
    try:
        a16 = AF.resample(torch.from_numpy(ref[:n]), POP_SR, 16000).numpy()
        b16 = AF.resample(torch.from_numpy(prot[:n]), POP_SR, 16000).numpy()
        n16 = min(len(a16), len(b16))
        return {
            "pesq": round(float(pesq(16000, a16[:n16], b16[:n16], "wb")), 3),
            "stoi": round(float(stoi(a16[:n16], b16[:n16], 16000)), 4),
            "reference": "原始输入音频（16 kHz 重采样；POP 不携带比特载荷）",
        }
    except Exception as exc:  # very short clips can fail PESQ
        return {"pesq": None, "stoi": None, "reference": "原始输入音频", "error": str(exc)}


def _extra_metrics(stats: Dict[str, Any]) -> list[Dict[str, str]]:
    return [
        {"label": "代理重构损失", "value": f"{stats['protected_mel_loss']:.4f}（干净 {stats['clean_mel_loss']:.4f}，"
                                          f"↓{stats['mel_loss_drop_pct']:.1f}%）"},
        {"label": "扰动 L∞", "value": f"{stats['linf']:.4f}（预算 ε={stats['epsilon']:.4f}）"},
        {"label": "SNR", "value": f"{stats['snr_db']:.1f} dB"},
        {"label": "模式", "value": "POP 固定首段补丁" if stats["mode"] == "POP" else "ESP 整段扰动"},
    ]


class PopAdapter(Adapter):
    info = MethodInfo(
        id="pop",
        name="POP",
        subtitle="Pivotal Objective Perturbation · 阻止 TTS 克隆",
        status="ready",
        description="发布前在语音中叠加对抗扰动，降低 VITS 代理模型的 Mel 重构损失（官方 POP 目标），使基于该语音微调的克隆模型难以泛化；不携带比特载荷。",
        fields=[
            {"name": "epsilon", "label": "扰动预算 ε（L∞）", "type": "range",
             "min": 0.004, "max": 0.05, "step": 0.001, "default": 0.031,
             "help": "论文默认 8/255≈0.0314；越大保护越强、音质越差"},
            {"name": "mode", "label": "扰动模式", "type": "text", "default": "POP",
             "placeholder": "POP / ESP", "help": "POP=固定首段补丁（论文默认），ESP=整段扰动"},
            {"name": "steps", "label": "优化步数", "type": "number", "default": 200, "min": 10, "max": 1000},
        ],
    )

    def busy(self) -> bool:
        return _LOCK.locked()

    def missing_weights(self) -> str:
        if SURROGATE_WEIGHTS.is_file():
            return ""
        return f"缺少 POP 代理权重：{SURROGATE_WEIGHTS}"

    def protect(self, input_path: Path, params: Dict[str, Any], job_dir: Path) -> Dict[str, Any]:
        cfg = _parse_params(params)
        if not SURROGATE_WEIGHTS.is_file():
            raise AdapterError(f"缺少 POP 代理权重：{SURROGATE_WEIGHTS}")

        started = time.perf_counter()
        if not _LOCK.acquire(timeout=180):
            raise AdapterBusy("推理队列繁忙，请稍后重试")
        try:
            wav = read_mono(input_path, POP_SR)
            duration = len(wav) / POP_SR
            if duration < _MIN_SECONDS:
                raise AdapterError(f"音频过短，至少 {_MIN_SECONDS:.1f} 秒")
            if duration > _MAX_SECONDS:
                raise AdapterError(f"音频过长，POP 限制 {_MAX_SECONDS:.0f} 秒")

            write_wav(job_dir / "original.wav", wav, POP_SR)
            surrogate = get_surrogate(SURROGATE_WEIGHTS, _DEVICE)
            protected, stats = surrogate.perturb(wav, cfg["mode"], cfg["epsilon"], cfg["steps"])
            write_wav(job_dir / "watermarked.wav", protected, POP_SR)
            np.save(job_dir / "perturbation.npy", (protected - wav).astype(np.float32))
            (job_dir / "metadata.json").write_text(json.dumps({
                "surrogate": SURROGATE_WEIGHTS.name,
                "architecture": surrogate.family,
                "note": "VITS posterior encoder + waveform decoder；文本/对齐/flow 不在 POP 梯度路径上",
                "stats": stats,
                "params": cfg,
            }, ensure_ascii=False, indent=2), encoding="utf-8")
        finally:
            _LOCK.release()

        elapsed = round(time.perf_counter() - started, 2)
        return {
            "method": self.info.id,
            "simulated": False,
            "bits_expected": "",
            "bits_decoded": "",
            "direct_mel_decoded": None,
            "bit_errors": None,
            "bit_accuracy": None,
            "metrics": _quality(wav, protected),
            "extra": _extra_metrics(stats),
            "duration_s": round(duration, 2),
            "elapsed_s": elapsed,
            "sample_rate": POP_SR,
            "params": cfg,
            "surrogate": {
                "checkpoint": SURROGATE_WEIGHTS.name,
                "architecture": surrogate.family,
                "clean_mel_loss": stats["clean_mel_loss"],
                "protected_mel_loss": stats["protected_mel_loss"],
            },
            "notes": "POP 不携带载荷：保护效果以代理 VITS 的 Mel 重构损失下降衡量（与官方 protect.py 的优化目标一致）。"
                     "代理模型为 VITS 的 posterior encoder + waveform decoder；文本、时长对齐与 flow 不参与该目标的梯度。",
        }

    def verify(self, input_path: Path, job_dir: Path, job_result: Dict[str, Any]) -> Dict[str, Any]:
        meta_path = job_dir / "metadata.json"
        if not meta_path.is_file():
            raise AdapterError("任务缺少验证所需文件")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        stats = meta.get("stats") or {}
        mode = stats.get("mode", "POP")
        clean_loss = float(stats.get("clean_mel_loss") or 0.0)
        if not SURROGATE_WEIGHTS.is_file():
            raise AdapterError(f"缺少 POP 代理权重：{SURROGATE_WEIGHTS}")

        if not _LOCK.acquire(timeout=180):
            raise AdapterBusy("推理队列繁忙，请稍后重试")
        try:
            wav = read_mono(input_path, POP_SR)
            if len(wav) / POP_SR > _MAX_SECONDS:
                raise AdapterError(f"音频过长，POP 限制 {_MAX_SECONDS:.0f} 秒")
            surrogate = get_surrogate(SURROGATE_WEIGHTS, _DEVICE)
            tensor = torch.from_numpy(wav).to(_DEVICE).view(1, 1, -1)
            with torch.no_grad():
                loss, _ = surrogate.mel_loss(tensor, mode)
            loss = float(loss)
        finally:
            _LOCK.release()

        original_path = job_dir / "original.wav"
        quality = {"pesq": None, "reference": "任务内原始音频"}
        if original_path.is_file():
            ref = read_mono(original_path, POP_SR)
            quality.update(_quality(ref, wav))

        drop = 100.0 * (1.0 - loss / clean_loss) if clean_loss > 0 else 0.0
        protected = clean_loss > 0 and loss < clean_loss
        return {
            "method": self.info.id,
            "simulated": False,
            "bits_expected": "",
            "bits_decoded": "",
            "bit_errors": None,
            "bit_accuracy": None,
            "protected": bool(protected),
            "metrics": quality,
            "extra": [
                {"label": "上传音频代理损失", "value": f"{loss:.4f}（干净 {clean_loss:.4f}）"},
                {"label": "相对干净样本", "value": f"损失下降 {drop:.1f}%"},
                {"label": "判定", "value": "检测到保护扰动" if protected else "未检测到明显扰动"},
            ],
            "notes": "POP 无载荷：以代理 VITS 的 Mel 重构损失是否低于干净样本判断保护是否仍在。"
                     "经过强压缩/重录后扰动可能失效。",
        }