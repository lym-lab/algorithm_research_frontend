"""A003 · 主动防御（Protecting Your Voice from Speech Synthesis Attacks, ACSAC 2023）适配器。

算法全部来自论文仓库 repos/a003/acsac（已做最小兼容性补丁，见 *.orig 备份）。
这里只做三件事：
  1. 把请求里的音频和参数翻译成论文代码的调用；
  2. 把 `mask_search_test` 的中间产物整理成前端要的 artifacts；
  3. 用同一套契约（相对地址 url、{"error": ...} 报错）返回。

关于依赖：
  * 原仓库要求 Python 3.8 + torch 1.12，但 torch 1.12 没有 RTX 4060（sm_89）的内核；
  * 本服务直接复用 A040 的环境（py3.10 + torch 2.1 + cu121），补了 Resemblyzer / opencv /
    webrtcvad 等小包，并修了 4 处兼容性问题（见 memory/2026-12-15.md）。
  * 模型权重是官方 AdaIN-VC（jjery2243542/adaptive_voice_conversion）的公开预训练权重
    vctk_model.ckpt + attr.pkl，放在 repos/a003/acsac/chou_model/。

关于耗时：
  mask_search_test 是**搜索式**的：每轮对未搜过的频窗 × 3 种 mask 逐个候选，每个候选要
  做一次 Griffin-Lim 重建 + repeat 次语音合成 + Resemblyzer 比对。单候选约 4 秒，
  一轮（48 候选）约 3.5 分钟。所以 rounds / repeat 都做成了可调参数。
"""
from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import soundfile as sf
import torch

from common import (
    ServiceError,
    artifact,
    load_audio_any,
    save_wav,
    write_json,
)

# ---- 把论文仓库加进 import 路径 ---------------------------------------------------------
_ACSAC_DIR = Path(__file__).resolve().parent.parent / "repos" / "a003" / "acsac"
if str(_ACSAC_DIR) not in sys.path:
    sys.path.insert(0, str(_ACSAC_DIR))
# 论文代码里有几处 `sys.path.append('SV2TTS')` 这种相对路径，只有 cwd 在 acsac/ 时才对。
# 服务从 server/ 启动，这里先把 SV2TTS 的绝对路径加进去，import encoder 才不会失败。
_SV2TTS_DIR = _ACSAC_DIR / "SV2TTS"
if str(_SV2TTS_DIR) not in sys.path:
    sys.path.append(str(_SV2TTS_DIR))

# 论文代码的 parameters.py 在 import 时就会 parse_args()；uvicorn 的 sys.argv 会把它弄崩。
# 这里临时清空 sys.argv 让它按默认值解析，解析完立刻还原。
_argv_backup = list(sys.argv)
sys.argv = [_argv_backup[0] if _argv_backup else "a003_service"]
try:
    import parameters as _a003_params  # noqa: F401
finally:
    sys.argv = _argv_backup

# 这些模块都在 parameters 之后导入（它们都 `from parameters import args`）
from data_utils import load_model as _load_chou_model, mel2wav as _mel2wav  # noqa: E402
from defense import mask_search_test as _mask_search_test  # noqa: E402
from defense_utils import (  # noqa: E402
    emb_simi as _emb_simi,
    evaluate_resemblyzer_sample as _eval_resemblyzer,
)
from inference import chous_infer as _chous_infer  # noqa: E402
from resemblyzer import VoiceEncoder  # noqa: E402

_A003_ARGS = _a003_params.args
_A003_MAX_SECONDS = 10.0      # 超过就截断：Griffin-Lim 与合成耗时随时长线性增长
CHOU_MODEL_DIR = _ACSAC_DIR / "chou_model"
DEFAULT_CONTENT = _ACSAC_DIR / "examples" / "content.wav"


class A003Service:
    """A003 / SampleMask。模型加载一次，按请求参数复用。"""

    def __init__(self, device: Optional[str] = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._lock = threading.Lock()
        self._model = None
        self._attr = None
        self._encoder = None
        self._model_device = None

    # ---- 模型 --------------------------------------------------------------------------
    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            model_dir = CHOU_MODEL_DIR
            if not (model_dir / "model.ckpt").exists() or not (model_dir / "attr.pkl").exists():
                raise ServiceError(
                    "缺少 Chou 模型权重（repos/a003/acsac/chou_model/model.ckpt）。"
                    "请按项目 README 下载官方 AdaIN-VC 预训练权重后重试。",
                    status=503,
                )
            model, _config, attr, device = _load_chou_model(str(model_dir))
            self._model = model
            self._attr = attr
            self._model_device = device
            # Resemblyzer 语音编码器（权重大约 17 MB，随包自带）
            self._encoder = VoiceEncoder()
            self.device = str(device)

    # ---- 参数校验 ----------------------------------------------------------------------
    @staticmethod
    def validate(params: Dict[str, Any]) -> Dict[str, Any]:
        def _num(name: str, default: float, lo: float, hi: float) -> float:
            try:
                v = float(params.get(name, default))
            except (TypeError, ValueError):
                raise ServiceError(f"参数 {name} 不是数字。")
            if not lo <= v <= hi:
                raise ServiceError(f"参数 {name} 超出范围 [{lo:g}, {hi:g}]。")
            return v

        rounds = int(_num("rounds", 2, 1, 16))
        repeat = int(_num("repeat", 1, 1, 5))
        tau_d = _num("tau_d", 0.06, 0.02, 0.20)
        return {"rounds": rounds, "repeat": repeat, "tau_d": tau_d}

    @staticmethod
    def estimate_seconds(cfg: Dict[str, Any], seconds: float) -> float:
        """非常粗的耗时估计（实测单候选 ~4.2 s / 7 s 音频）：候选数 = 3 * (b_num + (b_num-1) + ...)"""
        b_num = 16
        n_cand = 0
        for k in range(min(cfg["rounds"], b_num)):
            n_cand += 3 * (b_num - k)
        # 单项：griffin-lim(约 2.7 s @7s) + repeat * 合成(约 1.4 s)
        per = 2.7 * (seconds / 7.0) + cfg["repeat"] * 1.4
        return n_cand * per + 10.0

    # ---- 主流程 ------------------------------------------------------------------------
    def process(self, *, audio_path: Path, original_name: str,
                params: Dict[str, Any], run_dir: Path,
                content_path: Optional[Path] = None) -> Dict[str, Any]:
        cfg = self.validate(params)
        t_start = time.time()

        wav, sr = load_audio_any(audio_path)
        secs = wav.shape[-1] / sr
        if secs < 1.0:
            raise ServiceError("音频太短，至少需要 1 秒。")
        truncated = False
        if secs > _A003_MAX_SECONDS:
            wav = wav[:, : int(sr * _A003_MAX_SECONDS)]
            secs = _A003_MAX_SECONDS
            truncated = True

        tgt_path = run_dir / "target.wav"
        save_wav(tgt_path, wav, sr)

        src_path = content_path if content_path is not None else DEFAULT_CONTENT
        if not Path(src_path).exists():
            raise ServiceError("缺少驱动内容音频 content.wav。", status=503)

        self._ensure_loaded()
        model, attr, encoder = self._model, self._attr, self._encoder
        model_config = {"model": model, "attr": attr}

        # 1) 防御前的合成语音与相似度
        raw_infer = run_dir / "raw_infer.wav"
        _chous_infer(str(src_path), str(tgt_path), str(raw_infer), **model_config)
        qi_before = float(_emb_simi(str(tgt_path), str(raw_infer), encoder))

        # 2) 搜索最优频率掩码（SampleMask）
        ns = argparse.Namespace(**vars(_A003_ARGS))
        ns.system = "chou"
        ns.b_num = 16
        ns.repeat = cfg["repeat"]
        ns.tau_d = cfg["tau_d"]
        ns.max_epochs = cfg["rounds"]
        ns.load_es = False

        t_search = time.time()
        sample_mask, xd = _mask_search_test(
            ns, str(tgt_path), str(src_path), None,
            str(raw_infer), str(run_dir / "mask_tmp.wav"), str(run_dir / "mask_infer_tmp.wav"),
            None, encoder, model_config,
        )
        search_s = time.time() - t_search

        # 3) 保存保护后的音频（xd）
        wav_xd = _mel2wav(
            xd.T, _A003_ARGS.sample_rate, _A003_ARGS.preemph, _A003_ARGS.n_fft,
            _A003_ARGS.hop_length, _A003_ARGS.win_length, _A003_ARGS.n_mels,
            _A003_ARGS.ref_db, _A003_ARGS.max_db, _A003_ARGS.top_db,
        )
        xd_path = run_dir / "protected.wav"
        sf.write(str(xd_path), wav_xd, _A003_ARGS.sample_rate)

        # 4) 防御后：再合成一次，比较相似度
        xd_infer = run_dir / "protected_infer.wav"
        _chous_infer(str(src_path), str(xd_path), str(xd_infer), **model_config)
        qi_after = float(_emb_simi(str(tgt_path), str(xd_infer), encoder))

        # 5) 判定（Resemblyzer 阈值来自 Attack-VC：args.thres = 0.683）
        thres = float(_A003_ARGS.thres)
        before_success = bool(_eval_resemblyzer(_A003_ARGS, qi_before) == 1)
        after_success = bool(_eval_resemblyzer(_A003_ARGS, qi_after) == 1)

        report: Dict[str, Any] = {
            "method": "SampleMask (Zero / AN / GB frequency masks)",
            "paper": "Protecting Your Voice from Speech Synthesis Attacks, ACSAC 2023",
            "device": self.device,
            "parameters": cfg,
            "input": {
                "filename": original_name,          # 仅作元数据，不参与任何命令拼接
                "sample_rate": sr,
                "seconds": round(secs, 3),
                "truncated_to_max": truncated,
            },
            "surrogate": {
                "synthesis_model": "Chou's AdaIN-VC (official pretrained vctk_model.ckpt)",
                "metric": "Resemblyzer cosine similarity",
                "threshold": thres,
            },
            "result": {
                "QI_before": round(qi_before, 4),
                "QI_after": round(qi_after, 4),
                "attack_success_before": before_success,
                "attack_success_after": after_success,
                "sample_mask": [list(pair) for pair in sample_mask],
            },
            "timing": {
                "search_seconds": round(search_s, 2),
                "total_seconds": round(time.time() - t_start, 2),
            },
        }

        # 清掉中间临时 wav，只留成品
        for tmp in ("raw_infer.wav", "mask_tmp.wav", "mask_infer_tmp.wav"):
            (run_dir / tmp).unlink(missing_ok=True)

        report_path = run_dir / "report.json"
        write_json(report_path, report)

        artifacts: List[Dict[str, str]] = [
            artifact("audio", "保护后音频（可公开发布）", xd_path),
            artifact("audio", "防御后合成语音（攻击者视角）", xd_infer),
            artifact("json", "防御效果报告", report_path),
        ]

        if before_success and not after_success:
            message = (f"处理完成：合成语音与说话人的相似度由 {qi_before:.3f} 降到 {qi_after:.3f}，"
                       f"Resemblyzer 攻击由成功变为失败（阈值 {thres:.3f}）。")
        elif after_success:
            message = (f"处理完成：相似度由 {qi_before:.3f} 降到 {qi_after:.3f}，"
                       f"但仍在阈值 {thres:.3f} 之上（攻击仍会成功）。可增大搜索轮数 rounds 再试。")
        else:
            message = (f"处理完成：防御前相似度 {qi_before:.3f} 已低于阈值 {thres:.3f}，"
                       f"防御后为 {qi_after:.3f}。")

        return {"message": message, "artifacts": artifacts}
