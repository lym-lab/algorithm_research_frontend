"""A040 · Latent-Mark 适配器。

只做三件事：把请求参数翻译成 latentmark 的调用、把结果落盘、把结果整理成前端要的 artifacts。
算法本身完全交给论文仓库的 watermark_research/src/latentmark.py，不改一行。

关于校准（calibrate）：
  论文方法需要先用一批干净语音估计"没有水印时投影的分布"，得到 mu / sigma / tau。
  官方 calibrate() 收文件路径列表、每条取前 seconds 秒，耗时与文件数成正比。
  所以这里把结果 pickle 到 state/，服务启动后直接挂回模型实例，绝不每个请求重算。
  校准结果与 (view, axis, k) 绑定，换视图或换 k 必须重新校准。
"""
from __future__ import annotations

import importlib.util
import os
import pickle
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import numpy as np

from common import (
    STATE_DIR,
    ServiceError,
    artifact,
    clamp_duration,
    load_audio_any,
    save_wav,
    snr_db,
    write_json,
)

# ---- 把论文仓库的 src 加进 import 路径 -------------------------------------------------
_DEFAULT_SRC = Path(__file__).resolve().parent.parent / "repos" / "Latent-Mark" / "watermark_research" / "src"
LATENTMARK_SRC = Path(os.environ.get("LATENTMARK_SRC", str(_DEFAULT_SRC)))
if str(LATENTMARK_SRC) not in sys.path:
    sys.path.insert(0, str(LATENTMARK_SRC))

try:
    import latentmark as lm
except Exception as exc:  # 依赖没装好时给一句人话，而不是堆栈
    raise ImportError(
        f"无法导入 latentmark（{LATENTMARK_SRC}）。请先确认环境已按 setup_a040_env.sh 装好，"
        f"或用环境变量 LATENTMARK_SRC 指向 watermark_research/src。原始错误：{exc}"
    ) from exc


def _module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


# 视图 → 需要的第三方包。只有真正装上了的才对外暴露，避免前端选了跑不了。
_VIEW_BACKEND = {
    "snac_24": "snac", "snac_32": "snac", "snac_44": "snac",
    "dac_16": "dac", "dac_24": "dac", "dac_44": "dac",
    "encodec_24": "audiocraft", "encodec_32": "audiocraft", "encodec_48": "audiocraft",
}
_DSP_ATTACKS = ["gaussian", "amplitude", "lowpass", "resample"]


def available_views() -> List[str]:
    return [v for v, mod in _VIEW_BACKEND.items() if _module_available(mod)]


def available_attacks() -> List[str]:
    return ["none"] + available_views() + _DSP_ATTACKS


class A040Service:
    """线程安全：模型实例按 (view, axis, k, gamma, steps, target_sdr) 缓存。"""

    def __init__(self, device: Optional[str] = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._models: Dict[Tuple, Any] = {}
        self._lock = threading.Lock()

    # ---- 校准的存取 --------------------------------------------------------------------
    @staticmethod
    def calib_path(view: str, axis: str, k: float) -> Path:
        return STATE_DIR / f"calib_{view}_{axis}_k{k:g}.pkl"

    def save_calibration(self, view: str, axis: str, k: float, files: List[str],
                         seconds: float = 5.0, frames_per_file: int = 512) -> Dict[str, Any]:
        wm = lm.LatentMark([view], self.device, axis=axis, k=k, frames_per_file=frames_per_file)
        wm.calibrate(files, seconds=seconds)
        payload = {
            "view": view, "axis": axis, "k": float(k), "seconds": float(seconds),
            "frames_per_file": int(frames_per_file), "n_files": len(files),
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "calib": wm.calib,
        }
        with open(self.calib_path(view, axis, k), "wb") as f:
            pickle.dump(payload, f)
        return payload

    def _load_calibration(self, view: str, axis: str, k: float) -> Dict[str, Any]:
        path = self.calib_path(view, axis, k)
        if not path.exists():
            raise ServiceError(
                f"视图 {view} 还没有校准结果。请先运行 "
                f"python server/calibrate_a040.py --view {view} --audio_dir <干净语音目录>",
                status=503,
            )
        with open(path, "rb") as f:
            payload = pickle.load(f)
        if payload.get("view") != view or payload.get("axis") != axis or abs(payload.get("k", -1) - k) > 1e-9:
            raise ServiceError("校准文件与当前参数不匹配，请重新校准。", status=503)
        return payload

    # ---- 模型 --------------------------------------------------------------------------
    def get_model(self, view: str, axis: str, k: float, gamma: float,
                  steps: int, target_sdr: float):
        key = (view, axis, float(k), float(gamma), int(steps), float(target_sdr))
        with self._lock:
            if key not in self._models:
                wm = lm.LatentMark(
                    [view], self.device, axis=axis, k=k, gamma=gamma,
                    steps=steps, target_sdr=target_sdr,
                )
                wm.calib = self._load_calibration(view, axis, k)["calib"]
                self._models[key] = wm
            return self._models[key]

    # ---- 参数校验 ----------------------------------------------------------------------
    @staticmethod
    def validate(params: Dict[str, Any]) -> Dict[str, Any]:
        views, attacks = available_views(), available_attacks()
        if not views:
            raise ServiceError("服务没有可用的编解码器视图，请检查环境依赖。", status=503)

        mode = str(params.get("mode", "embed")).lower()
        if mode not in ("embed", "detect"):
            raise ServiceError("mode 只能是 embed 或 detect。")

        view = str(params.get("codec_view", views[0])).lower()
        if view not in views:
            raise ServiceError(f"codec_view 不支持 {view}，当前可用：{', '.join(views)}。")

        attack = str(params.get("attack", "none")).lower()
        if attack not in attacks:
            raise ServiceError(f"attack 不支持 {attack}，当前可用：{', '.join(attacks)}。")

        def _num(name: str, default: float, lo: float, hi: float) -> float:
            try:
                v = float(params.get(name, default))
            except (TypeError, ValueError):
                raise ServiceError(f"参数 {name} 不是数字。")
            if not lo <= v <= hi:
                raise ServiceError(f"参数 {name} 超出范围 [{lo:g}, {hi:g}]。")
            return v

        target_sdr = _num("target_sdr", 42.0, 20.0, 60.0)
        steps = int(_num("steps", 150, 10, 400))
        return {"mode": mode, "codec_view": view, "attack": attack,
                "target_sdr": target_sdr, "steps": steps}

    # ---- 主流程 ------------------------------------------------------------------------
    def process(self, *, audio_path: Path, original_name: str,
                params: Dict[str, Any], run_dir: Path) -> Dict[str, Any]:
        cfg = self.validate(params)
        t_start = time.time()

        wav, sr = load_audio_any(audio_path)
        wav, truncated = clamp_duration(wav, sr)

        wm = self.get_model(cfg["codec_view"], "cluster", 1.5, 1.5, cfg["steps"], cfg["target_sdr"])
        calib = wm.calib[cfg["codec_view"]]

        report: Dict[str, Any] = {
            "method": "Latent-Mark (Latent-Cluster)",
            "paper": "Latent-Mark: An Audio Watermark Robust to Neural Codec Compression, Interspeech 2026",
            "device": self.device,
            "parameters": cfg,
            "input": {
                "filename": original_name,          # 仅作元数据，不参与任何命令拼接
                "sample_rate": sr,
                "seconds": round(wav.shape[-1] / sr, 3),
                "truncated_to_max": truncated,
            },
            "calibration": {
                "view": cfg["codec_view"], "mu": calib.mu, "sigma": calib.sigma,
                "tau": calib.tau, "alpha": calib.alpha, "n_files": calib.n_files,
                "decision_rule": "score > 0 判为含水印（score 为各视图归一化余量的中位数）",
            },
        }
        artifacts: List[Dict[str, str]] = []

        # 原始音频的分数：用来确认干净音频不会被误判
        clean_margins = wm.margins(wav, sr)
        report["clean"] = self._score_block(clean_margins)

        if cfg["mode"] == "detect":
            report["timing"] = {"total_seconds": round(time.time() - t_start, 3)}
            path = run_dir / "report.json"
            write_json(path, report)
            artifacts.append(artifact("json", "检测报告", path))
            detected = report["clean"]["detected"]
            return {"message": "检测完成：未发现水印。" if not detected else "检测完成：发现水印。",
                    "artifacts": artifacts}

        # 嵌入
        t_embed = time.time()
        marked, _ = wm.embed(wav, sr)
        embed_seconds = round(time.time() - t_embed, 3)

        marked_sr = int(wm.wm_sr)
        marked_path = run_dir / "marked.wav"
        save_wav(marked_path, marked, marked_sr)
        artifacts.append(artifact("audio", "加水印后音频", marked_path))

        report["marked"] = self._score_block(wm.margins(marked, marked_sr))
        report["quality"] = {
            "snr_db": snr_db(lm.resample(wav, sr, marked_sr), marked),
            "target_sdr_db": cfg["target_sdr"],
        }
        report["timing"] = {"embed_seconds": embed_seconds}

        # 可选攻击：模拟压缩后再检测
        if cfg["attack"] != "none":
            t_attack = time.time()
            attacker = lm.make_attack(cfg["attack"], self.device)
            attacked = attacker(marked, marked_sr)
            attack_seconds = round(time.time() - t_attack, 3)

            attacked_path = run_dir / "attacked.wav"
            save_wav(attacked_path, attacked, marked_sr)
            artifacts.append(artifact("audio", f"攻击后音频（{cfg['attack']}）", attacked_path))

            report["attacked"] = self._score_block(wm.margins(attacked, marked_sr))
            report["attacked"]["attack"] = cfg["attack"]
            report["timing"]["attack_seconds"] = attack_seconds

        report["timing"]["total_seconds"] = round(time.time() - t_start, 3)

        report_path = run_dir / "report.json"
        write_json(report_path, report)
        artifacts.append(artifact("json", "检测报告", report_path))

        survived = report.get("attacked", {}).get("detected", True)
        if cfg["attack"] != "none":
            message = ("处理完成：水印在攻击后仍被检出。" if survived
                       else f"处理完成：水印在 {cfg['attack']} 攻击后未被检出。")
        else:
            message = "处理完成：水印已嵌入并自检通过。"
        return {"message": message, "artifacts": artifacts}

    @staticmethod
    def _score_block(margins: Dict[str, float]) -> Dict[str, Any]:
        """与 latentmark.LatentMark.detect() 完全一致：各视图归一化余量取中位数，> 0 判为含水印。"""
        score = float(np.median(list(margins.values())))
        return {"margins": {k: round(v, 6) for k, v in margins.items()},
                "score": round(score, 6),
                "detected": bool(score > 0.0)}
