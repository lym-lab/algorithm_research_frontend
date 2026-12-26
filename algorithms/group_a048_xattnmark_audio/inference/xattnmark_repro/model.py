"""XAttnMark model implementation (independent reproduction).

Architecture follows the paper:
- SEANet waveform encoder/decoder (AudioSeal/EnCodec style), latent dimension H=32.
- Shared bit-position embedding table E in R^{2K x H}.
- Generator message injection via temporal linear modulation W_M in R^{K x t'}.
- Detector: frame-level latent -> 2-class detection head + cross-attention message head.

Queue-specific choices are documented in main_queue/README.md.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Optional, Tuple

import torch
from torch import nn

from xattnmark_repro.vendor.seanet import (
    SEANetDecoder,
    SEANetEncoder,
    SEANetEncoderKeepDimension,
)

SEANET_HOP_LENGTH = 320


@dataclass
class ModelConfig:
    """Configuration for the XAttnMark watermark generator + detector."""

    nbits: int = 16
    latent_dim: int = 32  # H in the paper
    n_filters: int = 32
    ratios: Tuple[int, ...] = (8, 5, 4, 2)
    sample_rate: int = 16000
    segment_samples: int = 16000

    # generator backbone (matched to paper parameter count in ASSUMPTIONS A1)
    generator_residual_layers: int = 2
    generator_encoder_lstm: int = 2
    generator_decoder_lstm: int = 0

    # detector backbone (matched to paper parameter count in ASSUMPTIONS A1)
    detector_residual_layers: int = 1
    detector_lstm: int = 2

    # SEANet options (AudioSeal defaults)
    activation: str = "ELU"
    norm: str = "weight_norm"
    pad_mode: str = "constant"
    causal: bool = False
    true_skip: bool = True
    compress: int = 2
    residual_kernel_size: int = 3
    kernel_size: int = 7
    last_kernel_size: int = 7

    # ablations / variant switches
    message_conditioning: str = "temporal"  # "temporal" | "mean_repeat"
    message_head: str = "cross_attention"  # "cross_attention" | "linear"
    equal_phase_init: bool = False
    attention_rms_limit: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["ratios"] = list(self.ratios)
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ModelConfig":
        d = dict(d)
        if "ratios" in d:
            d["ratios"] = tuple(d["ratios"])
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    @property
    def hop_length(self) -> int:
        return math.prod(self.ratios)

    @property
    def latent_frames(self) -> int:
        """t' = floor(T / alpha) for a full training segment."""
        return self.segment_samples // self.hop_length


def _seanet_kwargs(cfg: ModelConfig, *, residual_layers: int, lstm: int, dimension: int) -> Dict[str, Any]:
    return dict(
        channels=1,
        dimension=dimension,
        n_filters=cfg.n_filters,
        n_residual_layers=residual_layers,
        ratios=list(cfg.ratios),
        activation=cfg.activation,
        activation_params={"alpha": 1.0},
        norm=cfg.norm,
        norm_params={},
        kernel_size=cfg.kernel_size,
        last_kernel_size=cfg.last_kernel_size,
        residual_kernel_size=cfg.residual_kernel_size,
        dilation_base=2,
        causal=cfg.causal,
        pad_mode=cfg.pad_mode,
        true_skip=cfg.true_skip,
        compress=cfg.compress,
        lstm=lstm,
        disable_norm_outer_blocks=0,
    )


class MessageEmbedding(nn.Module):
    """Shared embedding table E in R^{2K x H}.

    Bit j with value w_j (0/1) maps to index 2*j + w_j.
    """

    def __init__(self, nbits: int, latent_dim: int):
        super().__init__()
        self.nbits = nbits
        self.latent_dim = latent_dim
        self.table = nn.Embedding(2 * nbits, latent_dim)

    def lookup(self, msg: torch.Tensor) -> torch.Tensor:
        """msg: [B, K] binary tensor -> [B, K, H]."""
        if msg.dim() == 1:
            msg = msg.unsqueeze(0)
        positions = torch.arange(self.nbits, device=msg.device)
        indices = 2 * positions.unsqueeze(0) + msg.long()
        return self.table(indices)

    def merged(self) -> torch.Tensor:
        """Reshape E into E' in R^{K x 2H}, concatenating the two bit states."""
        return self.table.weight.view(self.nbits, 2 * self.latent_dim)


@torch.no_grad()
def initialize_decoder(decoder):
    """Only at construction. Match DC gains across stride phases without tying weights."""
    for layer in decoder.modules():
        if not isinstance(layer, (nn.Conv1d, nn.ConvTranspose1d)):
            continue
        if layer.bias is not None:
            layer.bias.zero_()
        if not isinstance(layer, nn.ConvTranspose1d):
            continue
        # Edit the underlying direction, never the transient weight_norm output.
        if hasattr(layer, "parametrizations"):
            v = layer.parametrizations.weight.original1
        elif hasattr(layer, "weight_v"):
            v = layer.weight_v
        else:
            v = layer.weight
        stride = layer.stride[0]
        if v.shape[-1] != 2 * stride:
            raise ValueError("Expected SEANet kernel size 2 * stride")
        phases = v.view(*v.shape[:2], 2, stride)
        phases.sub_(phases.mean(-2, keepdim=True) - phases.mean((-2,-1), keepdim=True))


class XAttnMarkGenerator(nn.Module):
    def __init__(self, cfg: ModelConfig, embedding: MessageEmbedding):
        super().__init__()
        self.cfg = cfg
        self.nbits = cfg.nbits
        self.latent_dim = cfg.latent_dim
        self.hop_length = cfg.hop_length
        self.t_prime = cfg.latent_frames
        self.embedding = embedding

        self.encoder = SEANetEncoder(
            **_seanet_kwargs(
                cfg,
                residual_layers=cfg.generator_residual_layers,
                lstm=cfg.generator_encoder_lstm,
                dimension=cfg.latent_dim,
            )
        )
        decoder_kwargs = _seanet_kwargs(
            cfg,
            residual_layers=cfg.generator_residual_layers,
            lstm=cfg.generator_decoder_lstm,
            dimension=cfg.latent_dim,
        )
        decoder_kwargs.update(
            final_activation=None, final_activation_params=None, trim_right_ratio=1.0
        )
        self.decoder = SEANetDecoder(**decoder_kwargs)
        if cfg.equal_phase_init:
            initialize_decoder(self.decoder)

        if cfg.message_conditioning == "temporal":
            # W_M in R^{K x t'}. Normalized init so that sum_k W_M[k,t] V[b,k,h]
            # has unit-scale variance (V has default N(0,1) embedding table).
            self.W_M = nn.Parameter(torch.empty(cfg.nbits, self.t_prime))
            nn.init.normal_(self.W_M, mean=0.0, std=1.0 / math.sqrt(cfg.nbits))
        elif cfg.message_conditioning == "mean_repeat":
            # Consume the full model's initialization draws without adding a parameter.
            # This keeps all subsequent detector and discriminator weights aligned.
            self.initial_template = nn.init.normal_(torch.empty(cfg.nbits,self.t_prime),mean=0.,std=1./math.sqrt(cfg.nbits))
            self.register_parameter("W_M", None)
        else:
            raise ValueError(f"Unknown message_conditioning: {cfg.message_conditioning}")

    def message_latent(self, msg: torch.Tensor, t_frames: int) -> torch.Tensor:
        """Return h_w in R^{B x t_frames x H}."""
        V = self.embedding.lookup(msg)  # [B, K, H]
        if self.cfg.message_conditioning == "temporal":
            if t_frames != self.t_prime:
                # Support arbitrary durations at inference: interpolate the temporal basis.
                wm = torch.nn.functional.interpolate(
                    self.W_M.unsqueeze(0),
                    size=t_frames,
                    mode="linear",
                    align_corners=False,
                ).squeeze(0)
            else:
                wm = self.W_M
            hw = torch.einsum("kt,bkh->bth", wm, V)  # [B, t, H]
        else:
            mean = V.mean(dim=1, keepdim=True)  # [B, 1, H]
            hw = mean.expand(-1, t_frames, -1)
        return hw

    def get_watermark(
        self, x: torch.Tensor, message: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (watermark residual, message). residual is length-trimmed to x."""
        if message is None:
            message = torch.randint(
                0, 2, (x.shape[0], self.nbits), device=x.device
            )
        if message.dim() == 1:
            message = message.unsqueeze(0).expand(x.shape[0], -1)

        hidden = self.encoder(x)  # [B, H, t']
        t_frames = hidden.shape[-1]
        hw = self.message_latent(message, t_frames)  # [B, t', H]
        hidden = hidden + hw.transpose(1, 2)  # [B, H, t']
        wm = self.decoder(hidden)
        wm = wm[..., : x.shape[-1]]
        return wm, message

    def forward(
        self,
        x: torch.Tensor,
        message: Optional[torch.Tensor] = None,
        alpha: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        wm, message = self.get_watermark(x, message)
        return x + alpha * wm, message


class XAttnMarkDetector(nn.Module):
    def __init__(self, cfg: ModelConfig, embedding: MessageEmbedding):
        super().__init__()
        self.cfg = cfg
        self.nbits = cfg.nbits
        self.latent_dim = cfg.latent_dim
        if cfg.message_head=="cross_attention":
            self.embedding = embedding

        det_kwargs = _seanet_kwargs(
            cfg,
            residual_layers=cfg.detector_residual_layers,
            lstm=cfg.detector_lstm,
            dimension=cfg.latent_dim,
        )
        det_kwargs["output_dim"] = cfg.latent_dim
        self.encoder = SEANetEncoderKeepDimension(**det_kwargs)
        self.detection_head = nn.Conv1d(cfg.latent_dim, 2, kernel_size=1)

        if cfg.message_head == "cross_attention":
            # W_dem in R^{T x K} (T = waveform-level length of the frame latent)
            self.W_dem = nn.Parameter(torch.empty(cfg.segment_samples, cfg.nbits))
            nn.init.normal_(self.W_dem, mean=0.0, std=1.0 / math.sqrt(cfg.segment_samples))
            self.W_Q = nn.Linear(cfg.latent_dim, cfg.latent_dim, bias=True)
            self.W_K = nn.Linear(2 * cfg.latent_dim, cfg.latent_dim, bias=True)
            self.W_V = nn.Linear(2 * cfg.latent_dim, cfg.latent_dim, bias=True)
            self.W_dec = nn.Linear(cfg.latent_dim, 1, bias=True)
        elif cfg.message_head == "linear":
            # AudioSeal-style: per-frame linear head, averaged over time.
            self.msg_linear = nn.Linear(cfg.latent_dim, cfg.nbits, bias=True)
        else:
            raise ValueError(f"Unknown message_head: {cfg.message_head}")

    def message_head(self, h_x: torch.Tensor) -> torch.Tensor:
        """h_x: [B, H, T] -> message logits [B, K]."""
        if self.cfg.message_head == "cross_attention":
            T = h_x.shape[-1]
            if T != self.cfg.segment_samples:
                raise ValueError(
                    f"cross-attention head expects frame latent length {self.cfg.segment_samples}, "
                    f"got {T}. Use fixed 1s chunks."
                )
            h_dem = torch.einsum("bht,tk->bkh", h_x, self.W_dem)  # [B, K, H]
            Q = self.W_Q(h_dem)  # [B, K, H]
            E_prime = self.embedding.merged()  # [K, 2H]
            K_mat = self.W_K(E_prime)  # [K, H]
            V_mat = self.W_V(E_prime)  # [K, H]
            scores = torch.einsum("bkh,jh->bkj", Q, K_mat) / math.sqrt(self.latent_dim)
            limit = self.cfg.attention_rms_limit
            if limit > 0 or getattr(self, "observe", False):
                centered = scores - scores.mean(-1, keepdim=True)
                rms = centered.square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
                if limit > 0:
                    scores = torch.where(rms > limit, centered / (rms / limit).clamp_min(1.0), scores)
            attn = torch.softmax(scores, dim=-1)
            if getattr(self, "observe", False):
                self.observation = (attn.detach(), rms.detach())
            out = torch.einsum("bkj,jh->bkh", attn, V_mat)
            out = torch.nn.functional.elu(out)
            logits = self.W_dec(out).squeeze(-1)  # [B, K]
            return logits
        # linear ablation
        # h_x [B, H, T] -> per-frame logits [B, T, K] -> mean over time
        logits = self.msg_linear(h_x.transpose(1, 2))
        return logits.mean(dim=1)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        h_x = self.encoder(x)  # [B, H, T]
        det_logits = self.detection_head(h_x)  # [B, 2, T]
        det_probs_frame = torch.softmax(det_logits, dim=1)
        detection_prob = det_probs_frame[:, 1, :].mean(dim=-1)  # [B]
        msg_logits = self.message_head(h_x)  # [B, K]
        return {
            "det_logits": det_logits,
            "det_probs_frame": det_probs_frame,
            "detection_prob": detection_prob,
            "msg_logits": msg_logits,
            "h_x": h_x,
        }


class XAttnMark(nn.Module):
    """Generator + detector with a shared message embedding table."""

    def __init__(self, cfg: Optional[ModelConfig] = None):
        super().__init__()
        self.cfg = cfg or ModelConfig()
        self.embedding = MessageEmbedding(self.cfg.nbits, self.cfg.latent_dim)
        self.generator = XAttnMarkGenerator(self.cfg, self.embedding)
        self.detector = XAttnMarkDetector(self.cfg, self.embedding)

    def forward_generator(self, x, message=None, alpha=1.0):
        return self.generator(x, message=message, alpha=alpha)

    def forward_detector(self, x):
        return self.detector(x)

    @torch.no_grad()
    def watermark(self, x, message=None, alpha=1.0):
        return self.generator(x, message=message, alpha=alpha)

    @staticmethod
    def count_parameters(module: nn.Module) -> int:
        return sum(p.numel() for p in module.parameters())

    def parameter_report(self) -> Dict[str, int]:
        # Unique parameter count for generator and detector, treating the shared table
        # as belonging to the generator (the detector's parameter count includes it only
        # in `detector_with_shared`).
        shared = sum(p.numel() for p in set(self.generator.parameters()) & set(self.detector.parameters()))
        gen = self.count_parameters(self.generator)
        det = self.count_parameters(self.detector)
        total = self.count_parameters(self)
        return {
            "generator": gen,
            "detector": det - shared,
            "detector_with_shared": det,
            "total_unique": total,
            "shared_embedding": shared,
        }
