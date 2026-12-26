"""Official AudioSeal 16-bit baseline wrapper using vendored SEANet blocks."""
from __future__ import annotations

from typing import Any, Dict, Optional

import torch
from torch import nn

from .vendor.seanet import SEANetDecoder, SEANetEncoder, SEANetEncoderKeepDimension


def _seanet_kwargs(
    dim: int,
    n_filters: int,
    n_residual_layers: int,
    lstm: int,
    ratios=(8, 5, 4, 2),
) -> Dict[str, Any]:
    return dict(
        channels=1,
        dimension=dim,
        n_filters=n_filters,
        n_residual_layers=n_residual_layers,
        ratios=list(ratios),
        activation="ELU",
        activation_params={"alpha": 1.0},
        norm="none",
        norm_params={},
        kernel_size=7,
        last_kernel_size=7,
        residual_kernel_size=3,
        dilation_base=2,
        causal=False,
        pad_mode="constant",
        true_skip=True,
        compress=2,
        lstm=lstm,
        disable_norm_outer_blocks=0,
    )


def fold_weight_norm_state_dict(sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Fold legacy weight_norm / parametrization keys into plain weights."""
    out: Dict[str, torch.Tensor] = {}
    g_keys = [k for k in sd if k.endswith(".weight_g")]
    for k, v in sd.items():
        if k.endswith(".weight_g") or k.endswith(".weight_v"):
            continue
        if k.endswith(".parametrizations.weight.original0") or k.endswith(
            ".parametrizations.weight.original1"
        ):
            continue
        out[k] = v
    for gkey in g_keys:
        prefix = gkey[: -len(".weight_g")]
        vkey = prefix + ".weight_v"
        if vkey not in sd:
            raise KeyError(f"missing {vkey}")
        g, v = sd[gkey], sd[vkey]
        norm = v.norm(dim=list(range(1, v.dim())), keepdim=True).clamp_min(1e-12)
        out[prefix + ".weight"] = g * v / norm
    for k0 in [k for k in sd if k.endswith(".parametrizations.weight.original0")]:
        prefix = k0[: -len(".parametrizations.weight.original0")]
        g, v = sd[k0], sd[prefix + ".parametrizations.weight.original1"]
        norm = v.norm(dim=list(range(1, v.dim())), keepdim=True).clamp_min(1e-12)
        out[prefix + ".weight"] = g * v / norm
    return out


class AudioSealGeneratorBaseline(nn.Module):
    def __init__(
        self,
        nbits: int = 16,
        dimension: int = 128,
        n_filters: int = 32,
        n_residual_layers: int = 1,
        lstm: int = 2,
    ):
        super().__init__()
        self.nbits = nbits
        self.dimension = dimension
        self.encoder = SEANetEncoder(**_seanet_kwargs(dimension, n_filters, n_residual_layers, lstm))
        dec_kw = _seanet_kwargs(dimension, n_filters, n_residual_layers, lstm)
        dec_kw.update(final_activation=None, final_activation_params=None, trim_right_ratio=1.0)
        self.decoder = SEANetDecoder(**dec_kw)
        self.msg_processor = nn.Embedding(2 * nbits, dimension)

    def msg_latent(self, msg: torch.Tensor, t_frames: int) -> torch.Tensor:
        positions = torch.arange(msg.shape[-1], device=msg.device)
        emb = self.msg_processor(2 * positions.unsqueeze(0) + msg.long())
        # Official AudioSeal sums the K bit embeddings.
        return emb.sum(dim=1).unsqueeze(-1).expand(-1, -1, t_frames)

    def get_watermark(self, x: torch.Tensor, message: Optional[torch.Tensor] = None):
        if message is None:
            message = torch.randint(0, 2, (x.shape[0], self.nbits), device=x.device)
        if message.dim() == 1:
            message = message.unsqueeze(0).expand(x.shape[0], -1)
        hidden = self.encoder(x)
        hidden = hidden + self.msg_latent(message, hidden.shape[-1])
        return self.decoder(hidden)[..., : x.shape[-1]], message

    def forward(self, x, message=None, alpha: float = 1.0):
        wm, message = self.get_watermark(x, message)
        return x + alpha * wm, message


class AudioSealDetectorBaseline(nn.Module):
    def __init__(
        self,
        nbits: int = 16,
        dimension: int = 128,
        n_filters: int = 32,
        n_residual_layers: int = 1,
        lstm: int = 2,
        output_dim: int = 32,
    ):
        super().__init__()
        self.nbits = nbits
        self.dimension = dimension
        kw = _seanet_kwargs(dimension, n_filters, n_residual_layers, lstm)
        kw["output_dim"] = output_dim
        self.detector = nn.Sequential(
            SEANetEncoderKeepDimension(**kw),
            nn.Conv1d(output_dim, 2 + nbits, kernel_size=1),
        )

    def forward(self, x: torch.Tensor):
        result = self.detector(x)
        det_prob = torch.softmax(result[:, :2, :], dim=1)[:, 1, :].mean(dim=-1)
        msg_logits = result[:, 2:, :].mean(dim=-1)
        return {
            "detection_prob": det_prob,
            "msg_prob": torch.sigmoid(msg_logits),
            "msg_logits": msg_logits,
            "raw": result,
        }


def load_audioseal_checkpoint(path, kind: str) -> Dict[str, torch.Tensor]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    sd = fold_weight_norm_state_dict(ckpt.get("model", ckpt.get("state_dict", ckpt)))
    if kind == "generator":
        sd = {
            ("msg_processor.weight" if k == "msg_processor.msg_processor.weight" else k): v
            for k, v in sd.items()
        }
    return sd


def load_audioseal_baseline(gen_path, det_path, device: str = "cpu"):
    gen = AudioSealGeneratorBaseline()
    missing, unexpected = gen.load_state_dict(
        load_audioseal_checkpoint(gen_path, "generator"), strict=False
    )
    if missing or unexpected:
        raise RuntimeError(
            f"generator load mismatch: missing={missing[:5]} unexpected={unexpected[:5]}"
        )
    det = AudioSealDetectorBaseline()
    missing, unexpected = det.load_state_dict(
        load_audioseal_checkpoint(det_path, "detector"), strict=False
    )
    if missing or unexpected:
        raise RuntimeError(
            f"detector load mismatch: missing={missing[:5]} unexpected={unexpected[:5]}"
        )
    return gen.to(device).eval(), det.to(device).eval()
