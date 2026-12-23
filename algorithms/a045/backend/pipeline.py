"""The real model pipeline behind ``POST /process``.

Nothing here is simulated.  The six checkpoints are the author-released files
audited in ``AUDIT.md`` A18, and the residual construction is
``audioseal_st/evaluate.py:127-137`` verbatim - shared by all five methods, so a
difference between methods is the multiplexer's doing, not a different residual
(same discipline as T302/T305).

Reporting caliber (D016 / D017): every report carries raw detector scores
*beside* the clean / A_only / P_only / Parallel columns of the same clip.  No
threshold is applied anywhere and no rate is computed.
"""
from __future__ import annotations

import hashlib
import json
import math
import resource
import sys
import time

import numpy as np
import torch

from . import settings as S
from .errors import JobTimeout, PipelineError

REPO = S.REPO


def _now_rss_mb() -> float:
    with open("/proc/self/statm", "rb") as fh:
        return int(fh.read().split()[1]) * resource.getpagesize() / 1048576


def _peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def to_mono_16k(wave: np.ndarray, sample_rate: int) -> torch.Tensor:
    """evaluate.py:114-119 - mean to mono, view (1,1,T), then resample to 16 kHz."""
    x = torch.from_numpy(np.ascontiguousarray(wave.mean(axis=1), dtype=np.float32)).view(1, 1, -1)
    if sample_rate != S.SR:
        import torchaudio
        x = torchaudio.functional.resample(x, sample_rate, S.SR)
    return x


def band_residual_energy(diff: torch.Tensor, x: torch.Tensor) -> dict:
    """t302_routing_diagnostics.spectral_split, same bands, same normalisation."""
    n_fft = 512
    window = torch.hann_window(n_fft)
    d = torch.stft(diff.flatten()[None], n_fft=n_fft, hop_length=256, window=window,
                   return_complex=True).abs()
    ref = torch.stft(x.flatten()[None], n_fft=n_fft, hop_length=256, window=window,
                     return_complex=True).abs()
    out = {}
    for name, (lo, hi) in {"0-1k": (0, 33), "1-4k": (33, 129), "4-8k": (129, 257)}.items():
        diff_energy = float(d[:, lo:hi].square().sum())
        ref_energy = float(ref[:, lo:hi].square().sum())
        out[name] = {"diff_energy": diff_energy, "ref_energy": ref_energy,
                     "ratio_db": float(10 * math.log10(max(diff_energy, 1e-30)
                                                       / max(ref_energy, 1e-30)))}
    return out


def mask_quantiles(values) -> dict:
    a = np.asarray(values, dtype=np.float64).ravel()
    return {"min": float(a.min()), "max": float(a.max()), "mean": float(a.mean()),
            "std": float(a.std()), "p10": float(np.percentile(a, 10)),
            "p50": float(np.percentile(a, 50)), "p90": float(np.percentile(a, 90)),
            "frac_gt_0.99": float((a > 0.99).mean()), "frac_lt_0.5": float((a < 0.5).mean())}


class RealPipeline:
    """Loads every checkpoint once, then serves jobs under a single-slot lock."""

    name = "real"

    def __init__(self, threads: int | None = None):
        self.threads = S.TORCH_THREADS if threads is None else threads
        self.loaded_at = None
        self.provenance = {}
        self._load_seconds = None

    # -- startup ---------------------------------------------------------------

    def startup(self) -> dict:
        started = time.time()
        torch.set_num_threads(self.threads)
        for path in (str(S.UPSTREAM_SRC), str(REPO / "scripts")):
            if path not in sys.path:
                sys.path.insert(0, path)
        try:
            from audioseal import AudioSeal
        except Exception as exc:  # pragma: no cover - environment failure only
            raise RuntimeError(f"audioseal 不可导入：{exc}") from exc
        import perth
        from audioseal_st.models import MaskNet

        converted = {
            "generator": REPO / "weights/converted/generator_base.restricted.pt",
            "detector": REPO / "weights/converted/detector_base.restricted.pt",
        }
        for key in ("generator", "detector"):
            if not converted[key].is_file():
                raise RuntimeError(
                    f"缺少转换后的受限权重 {converted[key]}；请先运行 "
                    f"scripts/convert_base_checkpoints.py（决策 D014）。")

        self.base_gen = AudioSeal.load_generator(str(converted["generator"]), nbits=16)
        self.adapted_gen = AudioSeal.load_generator(str(converted["generator"]), nbits=16)
        self.adapted_gen.load_state_dict(
            torch.load(REPO / "weights/generator.pt", map_location="cpu", weights_only=True))
        self.original_detector = AudioSeal.load_detector(str(converted["detector"]), nbits=16)
        self.detector = AudioSeal.load_detector(str(converted["detector"]), nbits=16)
        self.detector.load_state_dict(
            torch.load(REPO / "weights/detector.pt", map_location="cpu", weights_only=True))
        self.pm = perth.PerthImplicitWatermarker(device="cpu")
        self.pm.perth_net.eval()
        mask_config = json.loads((S.WORKTREE / "configs" / "masknet.json").read_text())
        self.mask_net = MaskNet(**mask_config)
        status = self.mask_net.load_state_dict(
            torch.load(REPO / "weights/masknet.pt", map_location="cpu", weights_only=True),
            strict=True)
        if status.missing_keys or status.unexpected_keys:
            raise RuntimeError(f"masknet.pt 状态字典不匹配：{status}")
        for model in (self.base_gen, self.adapted_gen, self.detector,
                      self.original_detector, self.mask_net):
            model.eval()

        import patfm as _patfm
        self._patfm = _patfm
        self.loaded_at = time.time()
        self._load_seconds = round(self.loaded_at - started, 3)
        self.provenance = {
            "pipeline_mode": self.name,
            "weights_sha256": {str(p.relative_to(REPO)): sha256_bytes(p.read_bytes())
                               for p in [converted["generator"], converted["detector"],
                                         REPO / "weights/generator.pt",
                                         REPO / "weights/detector.pt",
                                         REPO / "weights/masknet.pt"]},
            "masknet_config": mask_config,
            "masknet_parameters": sum(p.numel() for p in self.mask_net.parameters()),
            "upstream": {"worktree": str(S.UPSTREAM_SRC), "commit": "cebe3e6",
                         "residual_construction": "audioseal_st/evaluate.py:127-137 verbatim"},
            "model_versions": {
                "torch": torch.__version__,
                "torch_cuda_version": str(torch.version.cuda),
                "cuda_available": torch.cuda.is_available(),
                "threads": self.threads,
                "perth_internal_sample_rate": int(self.pm.perth_net.hp.sample_rate),
            },
            "seconds_to_load_models": self._load_seconds,
            "peak_rss_mb_at_startup": round(_peak_rss_mb(), 1),
        }
        return self.provenance

    # -- scoring ---------------------------------------------------------------

    def score(self, wave: torch.Tensor) -> dict:
        """evaluate.py:94-107, plus the window curve and the rounded contrast."""
        from audioseal_st.models import audioseal_outputs
        presence, _bits = audioseal_outputs(self.detector, wave)
        out = {"A": float(presence.mean())}
        windows = [float(v) for v in presence.flatten().tolist()]
        out["A_window_count"] = len(windows)
        if 1 < len(windows) <= 256:
            out["A_windows"] = windows
        out["A_original"] = float(audioseal_outputs(self.original_detector, wave)[0].mean())
        flat = wave.flatten().cpu().numpy()
        raw = np.asarray(self.pm.get_watermark(flat, sample_rate=S.SR, round=False), dtype=np.float64)
        hard = np.asarray(self.pm.get_watermark(flat, sample_rate=S.SR, round=True), dtype=np.float64)
        out["P"] = float(raw.mean())
        out["P_rounded"] = float(hard.mean())
        out["P_return_shape"] = list(raw.shape)
        out["P_min"] = float(raw.min())
        out["P_max"] = float(raw.max())
        if not all(math.isfinite(v) for v in out.values() if isinstance(v, float)):
            raise PipelineError("检测器返回了非有限分数，请检查输入音频。")
        return out

    # -- the job itself --------------------------------------------------------

    def run(self, method_id: str, x: torch.Tensor, params: dict, deadline: float) -> dict:
        from audioseal_st.quiet_methods_v2 import constrain
        stages = {}

        def checkpoint(label):
            if time.time() > deadline:
                raise JobTimeout(label)
            stages[label] = round(time.time() - t_start, 4)

        t_start = time.time()
        rss_before = _now_rss_mb()
        message_bits = params["message_bits"]
        msg = torch.tensor([[float(b) for b in message_bits]])
        n = x.shape[-1]

        with torch.inference_mode():
            # --- shared residuals, evaluate.py:127-137 verbatim ------------------
            da = constrain(x, self.adapted_gen.get_watermark(x, S.SR, message=msg), "calibrated")
            da = (x + da).clamp(-1, 1) - x
            db = (x + self.base_gen.get_watermark(x, S.SR, message=msg)).clamp(-1, 1) - x
            da = da * (db.square().mean(-1, keepdim=True)
                       / da.square().mean(-1, keepdim=True).clamp_min(1e-12)).sqrt().clamp(max=1)
            px = np.asarray(self.pm.apply_watermark(x.flatten().cpu().numpy(), sample_rate=S.SR),
                            dtype=np.float32).reshape(-1)
            px = np.pad(px[:n], (0, max(0, n - len(px))))
            dp = torch.from_numpy(px).view(1, 1, -1) - x
            checkpoint("residuals")

            d_parallel = da + dp
            mixes = {
                "A_only": x + da,
                "P_only": x + dp,
                "Parallel": x + d_parallel,
            }

            mask_report = None
            if method_id == "audio_seal":
                selected_key, y_raw = "A_only", mixes["A_only"]
            elif method_id == "perth":
                selected_key, y_raw = "P_only", mixes["P_only"]
            elif method_id == "parallel_ap":
                selected_key, y_raw = "Parallel", mixes["Parallel"]
            elif method_id == "masknet_at_p":
                m = self.mask_net(x)
                if m.shape != (1, 2, n):
                    raise PipelineError(f"路由器输出形状异常：{tuple(m.shape)}，应为 (1,2,{n})。")
                y_raw = x + m[:, :1] * da + m[:, 1:2] * dp
                selected_key = "MaskNet_AT_P"
                mixes[selected_key] = y_raw
                mask_report = {
                    "router": "audioseal_st.models.MaskNet, historical masknet.pt",
                    "channel_A": mask_quantiles(m[0, 0].numpy()),
                    "channel_P": mask_quantiles(m[0, 1].numpy()),
                    "note": "Eq. 5 对两通道各自独立过 sigmoid，通道之和不是常数；"
                            "这与本项目 PA-TFM 实现中先归一化再加 capacity 的固定和结构不同。",
                }
                checkpoint("router")
            elif method_id == "patfm":
                cfg = self._patfm.PatfmConfig(
                    rho=params["rho"], tonal_offset=params["tonal_offset"],
                    smooth_kernel=params["smooth_kernel"])
                scale_to = float(d_parallel.square().mean()) if params["power_match_to_parallel"] else None
                y_fused, (m_a, m_p), diag = self._patfm.fuse(x, da, dp, cfg, scale_to_power=scale_to)
                y_raw = y_fused
                selected_key = "PA-TFM"
                mixes[selected_key] = y_raw
                mask_report = {
                    "implementation": "本项目 scripts/patfm.py（论文 Eq. 4 结构，自设常数）",
                    "rho": cfg.rho, "tonal_offset": cfg.tonal_offset,
                    "smooth_kernel": cfg.smooth_kernel,
                    "stft": {"n_fft": cfg.n_fft, "hop": cfg.hop, "window": "hann"},
                    "local_snr_ramp_db": [cfg.lsnr_lo_db, cfg.lsnr_hi_db],
                    "quiet_gate": {"win": cfg.quiet_win, "amp": cfg.quiet_amp},
                    "channel_A": mask_quantiles(m_a.flatten().numpy()),
                    "channel_P": mask_quantiles(m_p.flatten().numpy()),
                    "sum_mean": diag["sum_mean"],
                    "flatness_mean": diag["flatness_mean"],
                    "local_snr_mean_db": diag["local_snr_mean_db"],
                    "residual_power_before_clamp": diag["residual_power"],
                    "clip_fraction_before_clamp": diag["clip_fraction"],
                    "power_matched_to_parallel": scale_to is not None,
                }
                checkpoint("patfm_fuse")
            else:  # pragma: no cover - the router in app.py guards this
                raise PipelineError(f"未知方法 ID：{method_id}")

            y = y_raw.clamp(-1, 1)
            checkpoint("mix")

            # --- controls first: D017 requires them beside every reported score ---
            scores = {}
            for label in ("clean", "A_only", "P_only", "Parallel"):
                scores[label] = self.score(mixes[label].clamp(-1, 1) if label != "clean" else x)
                checkpoint(f"score_{label}")
            if selected_key not in scores:
                scores[selected_key] = self.score(y)
                checkpoint(f"score_{selected_key}")

            d = y - x
            power = float(d.square().mean())
            objective = {
                "snr_db": float(10 * math.log10(max(float(x.square().mean()), 1e-12)
                                                / max(power, 1e-12))),
                "residual_power": power,
                "residual_rms": math.sqrt(power),
                "max_abs_residual": float(d.abs().max()),
                "output_peak_abs": float(y.abs().max()),
                "clip_fraction": float((y_raw.abs() > 1).float().mean()),
                "n_samples_clamped": int((y_raw.abs() > 1).sum()),
                "band_residual_energy": band_residual_energy(d, x),
                "residual_power_A": float(da.square().mean()),
                "residual_power_P": float(dp.square().mean()),
            }
            checkpoint("objective")

        stages["total"] = round(time.time() - t_start, 4)
        selected = scores[selected_key]
        report = {
            "method": {"id": method_id, "title": S.METHOD_TITLES[method_id],
                       "selected_column": selected_key},
            "parameters_used": params,
            "scores": {"selected": selected,
                       "controls": {k: scores[k] for k in ("clean", "A_only", "P_only", "Parallel")}},
            "deltas_vs_clean": {
                "A_minus_clean": selected["A"] - scores["clean"]["A"],
                "P_minus_clean": selected["P"] - scores["clean"]["P"],
                "A_minus_parallel": selected["A"] - scores["Parallel"]["A"],
                "P_minus_parallel": selected["P"] - scores["Parallel"]["P"],
            },
            "objective": objective,
            "masks": mask_report,
            "timings_seconds": stages,
            "memory_mb": {"rss_before_job": round(rss_before, 1),
                          "rss_after_job": round(_now_rss_mb(), 1),
                          "process_peak_since_start": round(_peak_rss_mb(), 1)},
        }
        return {"waveform": y.flatten().numpy().astype(np.float32),
                "sample_rate": S.SR, "report": report}
