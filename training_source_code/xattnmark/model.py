"""XAttnMark model implementation.

Architecture:
- SEANet waveform encoder/decoder, latent dimension H=32.
- Shared bit-position embedding table E in R^{2K x H}.
- Generator message injection via temporal linear modulation W_M in R^{K x t'}
  (or mean_repeat for the no_temporal ablation).
- Detector: frame-level latent -> 2-class detection head + cross-attention message
  head (or per-frame linear head for the no_crossattn ablation).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional, Tuple

import torch
from torch import nn

if __package__:
    from .vendor.seanet import SEANetDecoder, SEANetEncoder, SEANetEncoderKeepDimension
else:
    from vendor.seanet import SEANetDecoder, SEANetEncoder, SEANetEncoderKeepDimension


@dataclass
class ModelConfig:
    """Configuration for the XAttnMark watermark generator + detector."""

    nbits: int = 16
    latent_dim: int = 32
    n_filters: int = 32
    ratios: Tuple[int, ...] = (8, 5, 4, 2)
    sample_rate: int = 16000
    segment_samples: int = 16000

    # generator backbone
    generator_residual_layers: int = 2
    generator_encoder_lstm: int = 2
    generator_decoder_lstm: int = 0

    # detector backbone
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

    # ablations / initialization
    message_conditioning: str = "temporal"  # "temporal" | "mean_repeat"
    message_head: str = "cross_attention"  # "cross_attention" | "linear"
    equal_phase_init: bool = True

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
        return self.segment_samples // self.hop_length


def _seanet_kwargs(
    cfg: ModelConfig, *, residual_layers: int, lstm: int, dimension: int
) -> Dict[str, Any]:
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
    """Shared embedding table E in R^{2K x H}."""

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
def initialize_decoder(decoder: nn.Module) -> None:
    """Match DC gains across stride phases at construction without tying weights."""
    for layer in decoder.modules():
        if not isinstance(layer, (nn.Conv1d, nn.ConvTranspose1d)):
            continue
        if layer.bias is not None:
            layer.bias.zero_()
        if not isinstance(layer, nn.ConvTranspose1d):
            continue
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
        phases.sub_(phases.mean(-2, keepdim=True) - phases.mean((-2, -1), keepdim=True))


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
            self.W_M = nn.Parameter(torch.empty(cfg.nbits, self.t_prime))
            nn.init.normal_(self.W_M, mean=0.0, std=1.0 / math.sqrt(cfg.nbits))
        elif cfg.message_conditioning == "mean_repeat":
            # Consume the same RNG draws as the full model so subsequent
            # detector and discriminator weights stay aligned across ablations.
            self.initial_template = nn.init.normal_(
                torch.empty(cfg.nbits, self.t_prime),
                mean=0.0,
                std=1.0 / math.sqrt(cfg.nbits),
            )
            self.register_parameter("W_M", None)
        else:
            raise ValueError(f"Unknown message_conditioning: {cfg.message_conditioning}")

    def message_latent(self, msg: torch.Tensor, t_frames: int) -> torch.Tensor:
        """Return h_w in R^{B x t_frames x H}."""
        V = self.embedding.lookup(msg)
        if self.cfg.message_conditioning == "temporal":
            if t_frames != self.t_prime:
                wm = torch.nn.functional.interpolate(
                    self.W_M.unsqueeze(0),
                    size=t_frames,
                    mode="linear",
                    align_corners=False,
                ).squeeze(0)
            else:
                wm = self.W_M
            return torch.einsum("kt,bkh->bth", wm, V)
        return V.mean(dim=1, keepdim=True).expand(-1, t_frames, -1)

    def get_watermark(
        self, x: torch.Tensor, message: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (watermark residual, message), trimmed to input length."""
        if message is None:
            message = torch.randint(0, 2, (x.shape[0], self.nbits), device=x.device)
        if message.dim() == 1:
            message = message.unsqueeze(0).expand(x.shape[0], -1)

        hidden = self.encoder(x)
        hw = self.message_latent(message, hidden.shape[-1])
        wm = self.decoder(hidden + hw.transpose(1, 2))[..., : x.shape[-1]]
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
        if cfg.message_head == "cross_attention":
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
            self.W_dem = nn.Parameter(torch.empty(cfg.segment_samples, cfg.nbits))
            nn.init.normal_(self.W_dem, mean=0.0, std=1.0 / math.sqrt(cfg.segment_samples))
            self.W_Q = nn.Linear(cfg.latent_dim, cfg.latent_dim, bias=True)
            self.W_K = nn.Linear(2 * cfg.latent_dim, cfg.latent_dim, bias=True)
            self.W_V = nn.Linear(2 * cfg.latent_dim, cfg.latent_dim, bias=True)
            self.W_dec = nn.Linear(cfg.latent_dim, 1, bias=True)
        elif cfg.message_head == "linear":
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
            h_dem = torch.einsum("bht,tk->bkh", h_x, self.W_dem)
            Q = self.W_Q(h_dem)
            E_prime = self.embedding.merged()
            K_mat = self.W_K(E_prime)
            V_mat = self.W_V(E_prime)
            scores = torch.einsum("bkh,jh->bkj", Q, K_mat) / math.sqrt(self.latent_dim)
            observe = getattr(self, "observe", False)
            if observe:
                centered = scores - scores.mean(-1, keepdim=True)
                rms = centered.square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
            attn = torch.softmax(scores, dim=-1)
            if observe:
                self.observation = (attn.detach(), rms.detach())
            out = torch.nn.functional.elu(torch.einsum("bkj,jh->bkh", attn, V_mat))
            return self.W_dec(out).squeeze(-1)
        return self.msg_linear(h_x.transpose(1, 2)).mean(dim=1)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        h_x = self.encoder(x)
        det_logits = self.detection_head(h_x)
        det_probs_frame = torch.softmax(det_logits, dim=1)
        return {
            "det_logits": det_logits,
            "det_probs_frame": det_probs_frame,
            "detection_prob": det_probs_frame[:, 1, :].mean(dim=-1),
            "msg_logits": self.message_head(h_x),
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

    @torch.no_grad()
    def watermark(self, x, message=None, alpha=1.0):
        return self.generator(x, message=message, alpha=alpha)
