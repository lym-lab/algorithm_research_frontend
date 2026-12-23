"""PA-TFM, the paper's training-free time-frequency multiplexer (arXiv:2511.02278v3 Eq. 4).

    X~(t,f) = X(t,f) + M_A(t,f)·D_A(t,f) + M_P(t,f)·D_P(t,f)

D_i is the complex STFT of the i-th watermark residual δ_i = W_i(x) - x and
M_i ∈ [0,1] is a real, non-negative mask, so nothing here rotates phase; the
inverse transform is taken on the fused complex spectrum (magnitude-only
reconstruction is NOT used, per A2.1).

The paper only says the masks come from "frame-level local SNR and spectral
flatness" as an auditory-masking heuristic, with the weights sum fixed and an
A-dominant → P-dominant linear sweep selected by parameter search.  It gives no
formula, no STFT size, no thresholds (AUDIT A2.1 / U5).  Every constant in
PatfmConfig is therefore **our own choice**, registered as such; this is an
implementation of the paper's *structure*, not a reproduction of its numbers.
"""
from dataclasses import dataclass, asdict

import torch
import torch.nn.functional as F

__all__ = ["PatfmConfig", "masks", "fuse", "residual_snr_db"]


@dataclass(frozen=True)
class PatfmConfig:
    # 512/128/hann is the author's own STFT setting for spectral residual shaping
    # (models.py:85-90), so it is the least surprising choice for a neighbour.
    n_fft: int = 512
    hop: int = 128
    # --- heuristic 1: energetic masking from frame-level local SNR -----------
    lsnr_lo_db: float = -6.0     # below this the bin cannot hide anything
    lsnr_hi_db: float = 12.0     # above this the mask saturates
    # --- quiet gate: the only audibility numbers the paper discloses (Eq. 7) -
    quiet_win: int = 513
    quiet_amp: float = 0.01
    # --- heuristic 2: spectral flatness -> which watermark gets the frame ----
    tonal_offset: float = 0.5    # weight floor of the tonal-preferred branch
    # rho = A-share of the fixed weight sum: rho=1 is A-dominant, rho=0 P-dominant
    rho: float = 0.5
    # mask smoothing before iSTFT, as the paper requires
    smooth_kernel: int = 3
    eps: float = 1e-8

    def as_dict(self):
        return asdict(self)


def _stft(x: torch.Tensor, cfg: PatfmConfig, window: torch.Tensor):
    return torch.stft(x.squeeze(1), cfg.n_fft, cfg.hop, window=window,
                      return_complex=True, center=True)


def local_snr_db(power: torch.Tensor, cfg: PatfmConfig) -> torch.Tensor:
    """Bin energy against its own smoothed spectral neighbourhood (7 bins x 5 frames).

    A positive value means the bin stands above its local background, which is
    where simultaneous masking is strongest.
    """
    floor = F.avg_pool2d(power.unsqueeze(1), (7, 5), stride=1, padding=(3, 2),
                         count_include_pad=False).squeeze(1)
    return 10.0 * torch.log10((power + cfg.eps) / (floor + cfg.eps))


def spectral_flatness(power: torch.Tensor, cfg: PatfmConfig) -> torch.Tensor:
    """Geometric mean over arithmetic mean of per-frame bin power, in (0, 1]."""
    p = power + cfg.eps
    geo = torch.exp(p.log().mean(dim=-2, keepdim=True))
    return geo / p.mean(dim=-2, keepdim=True)


def quiet_gate(x: torch.Tensor, n_frames: int, cfg: PatfmConfig) -> torch.Tensor:
    """Frame-level gate from the 513-sample moving-average magnitude (Eq. 7 numbers).

    Frames are taken at the STFT frame centres (stride = hop), matching the
    support torch.stft analyses with center=True.  The magnitude is replicate
    padded so the outermost frames still average real samples: zero padding
    here would silently close the gate on the trailing frames.
    """
    p = F.pad(x.abs(), (cfg.quiet_win // 2, cfg.quiet_win // 2 + cfg.hop), mode="replicate")
    env = F.avg_pool1d(p, cfg.quiet_win, stride=cfg.hop)[..., :n_frames]
    if env.shape[-1] < n_frames:
        env = F.pad(env, (0, n_frames - env.shape[-1]), mode="replicate")
    return (env / cfg.quiet_amp).clamp(0.0, 1.0)


def _smooth(m: torch.Tensor, cfg: PatfmConfig) -> torch.Tensor:
    """Border-aware mask smoothing (the paper requires smoothing before iSTFT).

    Replicate padding, not zero padding: a constant mask has to stay constant,
    otherwise the outermost frequency bins and frames get silently attenuated.
    """
    k = cfg.smooth_kernel
    p = k // 2
    m = F.pad(m.unsqueeze(1), (p, p, p, p), mode="replicate")
    # stride must be given: F.avg_pool2d defaults it to the kernel size
    return F.avg_pool2d(m, (k, k), stride=1).squeeze(1)


def _pad_short(x: torch.Tensor, n_fft: int):
    """torch.stft reflect-pads half a window, so anything under n_fft is padded here."""
    n = x.shape[-1]
    return (x, n) if n >= n_fft else (F.pad(x, (0, n_fft - n)), n)


def masks(x: torch.Tensor, cfg: PatfmConfig = PatfmConfig(), window=None):
    """Return (M_A, M_P, diagnostics). Shapes are (B, n_fft//2+1, T), values in [0, 1].

    Signals shorter than one window are zero padded to n_fft first, so the grid
    always exists; the padded tail is silent and gets a zero quiet gate.
    """
    if x.ndim != 3 or x.shape[1] != 1:
        raise ValueError(f"expected (B, 1, L) mono float, got {tuple(x.shape)}")
    x, _ = _pad_short(x, cfg.n_fft)
    window = torch.hann_window(cfg.n_fft, device=x.device, dtype=x.dtype) if window is None else window
    power = _stft(x, cfg, window).abs().square()
    n_freq, n_frames = power.shape[-2], power.shape[-1]

    capacity = ((local_snr_db(power, cfg) - cfg.lsnr_lo_db)
                / (cfg.lsnr_hi_db - cfg.lsnr_lo_db)).clamp(0.0, 1.0) * quiet_gate(x, n_frames, cfg)
    tonal = (1.0 - spectral_flatness(power, cfg)).clamp(0.0, 1.0)

    # fixed-sum partition: the two shares always add up to `capacity`
    s_a = cfg.rho * (cfg.tonal_offset + tonal)
    s_p = (1.0 - cfg.rho) * (cfg.tonal_offset + (1.0 - tonal))
    total = (s_a + s_p).clamp_min(cfg.eps)
    m_a = _smooth(capacity * (s_a / total), cfg).clamp(0.0, 1.0)
    m_p = _smooth(capacity * (s_p / total), cfg).clamp(0.0, 1.0)
    diag = {"shape": list(m_a.shape), "a_mean": float(m_a.mean()), "p_mean": float(m_p.mean()),
            "sum_mean": float((m_a + m_p).mean()),
            "a_max": float(m_a.max()), "p_max": float(m_p.max()),
            "frac_both_above_0.5": float(((m_a > 0.5) & (m_p > 0.5)).float().mean()),
            "flatness_mean": float(spectral_flatness(power, cfg).mean()),
            "local_snr_mean_db": float(local_snr_db(power, cfg).mean())}
    return m_a, m_p, diag


def fuse(x: torch.Tensor, da: torch.Tensor, dp: torch.Tensor,
         cfg: PatfmConfig = PatfmConfig(), scale_to_power: float | None = None):
    """Apply Eq. 4 to the two given residuals; returns (y, masks, diagnostics).

    `scale_to_power` is our own control, not the paper's: it rescales the fused
    residual so its total power equals that reference, which separates "energy
    moved in the time-frequency plane" from "less energy injected".
    """
    x, n_orig = _pad_short(x, cfg.n_fft)
    if da.shape[-1] != n_orig or dp.shape[-1] != n_orig:
        raise ValueError(
            f"residual length {da.shape[-1]}/{dp.shape[-1]} != carrier length {n_orig}")
    if x.shape[-1] != n_orig:
        pad = (0, x.shape[-1] - n_orig)
        da, dp = F.pad(da, pad), F.pad(dp, pad)
    window = torch.hann_window(cfg.n_fft, device=x.device, dtype=x.dtype)
    m_a, m_p, diag = masks(x, cfg, window)
    d_a = _stft(da, cfg, window)
    d_p = _stft(dp, cfg, window)
    if not (d_a.shape[-2:] == d_p.shape[-2:] == m_a.shape[-2:]):
        raise ValueError(f"length mismatch: residuals {tuple(d_a.shape)} vs carrier {tuple(m_a.shape)}")
    fused = _stft(x, cfg, window) + m_a * d_a + m_p * d_p
    y = torch.istft(fused, cfg.n_fft, cfg.hop, window=window,
                    length=x.shape[-1]).unsqueeze(1)[..., :n_orig]
    x = x[..., :n_orig]
    if scale_to_power is not None:
        delta = y - x
        y = x + delta * (torch.as_tensor(scale_to_power, dtype=x.dtype)
                         / delta.square().mean().clamp_min(1e-30)).sqrt()
        diag["power_matched_to"] = float(scale_to_power)
    diag["residual_power"] = float((y - x).square().mean())
    diag["clip_fraction"] = float((y.abs() > 1.0).float().mean())
    return y, (m_a, m_p), diag


def residual_snr_db(x: torch.Tensor, y: torch.Tensor) -> float:
    return float(10 * torch.log10(x.square().mean().clamp_min(1e-12)
                                  / (y - x).square().mean().clamp_min(1e-12)))
