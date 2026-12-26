"""Training loop for XAttnMark.

Final recipe: 73k steps, batch 16, 1s 16 kHz audio, constant Adam lr=1e-5
betas=(0.4, 0.9), EMA 0.99, gradient-norm quality balancing from step 59k,
and validation-based edit sampling probability updates every 1k steps.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .augmentations import EDIT_NAMES, NUM_EDITS, Augmentations
from .common import write
from .discriminator import AdversarialLoss, MultiScaleSTFTDiscriminator
from .losses import LossBalancer, MultiScaleMelSpectrogramLoss, TFMaskingLoss
from .model import ModelConfig, XAttnMark
from .schedule import monitor_at, probe_at


def combine(task: torch.Tensor, quality: torch.Tensor, task_norm: float):
    q = float(quality.flatten(1).norm(dim=1).mean())
    if not (math.isfinite(q) and math.isfinite(task_norm)):
        raise FloatingPointError("nonfinite gradients")
    return task + quality, dict(
        raw_quality_gnorm=q,
        q_budget=None,
        applied_q_scale=1.0,
        applied_q_norm=q,
        q_target=None,
        applied_q_ratio=q / task_norm if task_norm else None,
    )


def message_loss_eq1(msg_logits: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
    """Paper Eq.1: sum Bernoulli BCE over all K bits, then average over the batch."""
    per_bit = F.binary_cross_entropy_with_logits(
        msg_logits, message.float(), reduction="none"
    )
    return per_bit.sum(dim=1).mean()


def sample_detection_loss(pos_out: Dict[str, Any], neg_out: Dict[str, Any]) -> torch.Tensor:
    """Per-sample detection negative log-likelihood."""
    eps = 1e-7
    pos = pos_out["detection_prob"].clamp_min(eps)
    neg = neg_out["detection_prob"].clamp_min(eps)
    return -torch.log(pos).mean() - torch.log((1.0 - neg).clamp_min(eps)).mean()


@dataclass
class TrainConfig:
    # data
    bank_path: str = ""
    val_bank_path: str = ""
    total_steps: int = 73000
    batch_size: int = 16
    segment_samples: int = 16000
    # optimization
    lr: float = 1e-5
    betas: Tuple[float, float] = (0.4, 0.9)
    weight_decay: float = 0.0
    ema_decay: float = 0.99
    seed: int = 119
    # schedule
    quality_balance_step: int = 59000
    quality_policy: str = "paper_final_v1"
    edit_update_every: int = 1000
    val_per_edit: int = 128
    monitor_per_edit: int = 256
    # loss weights
    lambda_tf: float = 1.0
    lambda_adv: float = 1.0
    lambda_feat: float = 1.0
    lambda_l1: float = 0.1
    lambda_msspec: float = 2.0
    lambda_detect: float = 10.0
    lambda_message: float = 10.0
    use_tf: bool = True
    tf_params: Dict[str, Any] = field(default_factory=dict)
    msspec_params: Dict[str, Any] = field(default_factory=dict)
    discriminator_params: Dict[str, Any] = field(default_factory=dict)
    model: Dict[str, Any] = field(default_factory=dict)
    enable_encodec: bool = True
    # logging / checkpointing
    log_dir: str = "runs/paper_73k"
    save_every: int = 500
    keep_last: int = 3
    log_every: int = 50
    milestones: List[int] = field(default_factory=list)
    resume: bool = True
    # quality balancing
    balancer_ema_decay: float = 0.999
    balancer_total_norm: float = 1.0

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["betas"] = list(self.betas)
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "TrainConfig":
        d = dict(d)
        if "betas" in d:
            d["betas"] = tuple(d["betas"])
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


class BankData:
    """int16 memmap training bank of shape [N, T]."""

    def __init__(self, path: str, total_samples: int, seed: int):
        self.path = path
        data = np.load(path, mmap_mode="r")
        if data.ndim != 2:
            raise ValueError(f"bank must be 2D [N,T], got {data.shape}")
        self.data = data
        self.N = data.shape[0]
        self.T = data.shape[1]
        self.total_samples = total_samples
        perm = np.random.default_rng(seed).permutation(self.N)
        if total_samples <= self.N:
            self.indices = perm[:total_samples].astype(np.int64)
        else:
            self.indices = np.resize(perm, total_samples).astype(np.int64)

    def batch(self, step: int, batch_size: int) -> torch.Tensor:
        start = step * batch_size
        idx = self.indices[start : start + batch_size]
        arr = np.asarray(self.data[idx], dtype=np.float32) / 32768.0
        return torch.from_numpy(arr).unsqueeze(1)


class ValBank:
    def __init__(self, path: str):
        data = np.load(path, mmap_mode="r")
        if data.ndim != 2:
            raise ValueError(f"val bank must be 2D [N,T], got {data.shape}")
        self.data = data

    def get(self, idx: np.ndarray) -> torch.Tensor:
        arr = np.asarray(self.data[idx], dtype=np.float32) / 32768.0
        return torch.from_numpy(arr).unsqueeze(1)


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float):
        self.decay = decay
        self.state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: nn.Module):
        d = self.decay
        pairs = list(model.state_dict().items())
        dst = [self.state[k] for k, v in pairs if v.is_floating_point()]
        src = [v for k, v in pairs if v.is_floating_point()]
        torch._foreach_mul_(dst, d)
        torch._foreach_add_(dst, src, alpha=1.0 - d)
        for k, v in pairs:
            if not v.is_floating_point():
                self.state[k].copy_(v)

    def load_into(self, model: nn.Module):
        model.load_state_dict(self.state, strict=True)


@torch.no_grad()
def evaluate_edit_accuracy(
    model: XAttnMark,
    val_bank: ValBank,
    batch_size: int,
    per_edit: int,
    device: str,
    augmentations: Augmentations,
    seed: int = 0,
    sample_offset: int = 0,
) -> Dict[str, Dict[str, float]]:
    """Compute per-edit bit, detection, and attribution accuracy on the validation slice."""
    model.eval()
    K = model.cfg.nbits
    N = val_bank.data.shape[0]
    nsamples = min(per_edit, max(0, N - sample_offset))
    if not nsamples:
        raise ValueError("empty validation slice")
    clean = val_bank.get(np.arange(sample_offset, sample_offset + nsamples)).to(device)
    rng = np.random.default_rng(seed)
    n_pool = max(100, nsamples)
    pool = torch.from_numpy(rng.integers(0, 2, size=(n_pool, K), dtype=np.int64).astype(np.float32)).to(device)
    msgs = pool[:nsamples]
    marked = torch.cat(
        [
            x + model.generator.get_watermark(x, m)[0]
            for x, m in zip(clean.split(batch_size), msgs.split(batch_size))
        ]
    )
    results: Dict[str, Dict[str, float]] = {}
    cuda_devices = (
        [torch.cuda.current_device()]
        if (device.startswith("cuda") and torch.cuda.is_available())
        else []
    )
    for edit in EDIT_NAMES:
        with torch.random.fork_rng(devices=cuda_devices):
            torch.manual_seed(seed + EDIT_NAMES.index(edit))
            bit_correct = 0
            total_bits = 0
            det_correct = 0
            det_neg_correct = 0
            attr_correct = 0
            attr_total = 0
            for start in range(0, nsamples, batch_size):
                xb = clean[start : start + batch_size]
                mb = msgs[start : start + batch_size]
                xw = marked[start : start + batch_size]
                if edit == "identity":
                    aug_x, aug_xw = xb, xw
                else:
                    aug_x, aug_xw, _ = augmentations.apply_pair(edit, xb, xw)
                out = model.detector(torch.cat([aug_xw, aug_x]))
                pos, neg = out["detection_prob"].chunk(2)
                pred = (torch.sigmoid(out["msg_logits"][: len(mb)]) > 0.5).float()
                bit_correct += (pred == mb.float()).sum().item()
                total_bits += mb.numel()
                det_correct += (pos > 0.5).float().sum().item()
                det_neg_correct += (neg <= 0.5).float().sum().item()
                dist = (pred.unsqueeze(1) != pool.unsqueeze(0)).sum(dim=-1)
                nearest = dist.argmin(dim=-1)
                true_idx = torch.arange(start, start + mb.shape[0], device=device)
                detected = pos > 0.5
                attr_correct += ((nearest == true_idx) & detected).float().sum().item()
                attr_total += detected.float().sum().item()
            results[edit] = {
                "bit_acc": bit_correct / max(1, total_bits),
                "det_acc": (det_correct + det_neg_correct) / max(1, 2 * nsamples),
                "tpr": det_correct / max(1, nsamples),
                "tnr": det_neg_correct / max(1, nsamples),
                "attr_acc": attr_correct / max(1, attr_total),
            }
    model.train()
    return results


def update_edit_probs(accs: Dict[str, Dict[str, float]], eps: float = 0.01) -> torch.Tensor:
    """p_g = (1 - acc_g) / sum(1 - acc_q) + eps, then normalized."""
    vals = np.array([max(1e-6, 1.0 - accs[n]["bit_acc"]) for n in EDIT_NAMES], dtype=np.float64)
    vals = vals / vals.sum() + eps
    vals = vals / vals.sum()
    return torch.tensor(vals, dtype=torch.float32)


def _rng_state() -> Dict[str, Any]:
    state = {
        "torch": torch.get_rng_state(),
        "numpy": np.random.get_state(),
        "python": random.getstate(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state: Dict[str, Any]):
    torch_state = torch.as_tensor(state["torch"], dtype=torch.uint8)
    if torch_state.device.type != "cpu":
        torch_state = torch_state.cpu()
    torch.set_rng_state(torch_state)
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])
    if "cuda" in state and torch.cuda.is_available():
        cuda_states = [
            s.cpu() if isinstance(s, torch.Tensor) else torch.as_tensor(s, dtype=torch.uint8)
            for s in state["cuda"]
        ]
        if len(cuda_states) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(cuda_states)


def save_checkpoint(path: str, state: Dict[str, Any]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)


def _config_hash(cfg: TrainConfig) -> str:
    s = json.dumps(cfg.to_dict(), sort_keys=True, default=str)
    return hashlib.sha256(s.encode()).hexdigest()[:16]


class Trainer:
    def __init__(self, cfg: TrainConfig, device: Optional[str] = None):
        self.cfg = cfg
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)
        random.seed(cfg.seed)
        os.makedirs(cfg.log_dir, exist_ok=True)

        model_cfg = ModelConfig.from_dict(cfg.model) if cfg.model else ModelConfig()
        self.model = XAttnMark(model_cfg).to(self.device)
        self.ema = ModelEMA(self.model, cfg.ema_decay)

        torch.manual_seed(cfg.seed + 913)  # independent of the selected message head
        self.discriminator = MultiScaleSTFTDiscriminator(**dict(cfg.discriminator_params)).to(
            self.device
        )
        self.opt_g = torch.optim.Adam(
            self.model.parameters(),
            lr=cfg.lr,
            betas=cfg.betas,
            weight_decay=cfg.weight_decay,
            foreach=True,
        )
        self.opt_d = torch.optim.Adam(
            self.discriminator.parameters(),
            lr=cfg.lr,
            betas=cfg.betas,
            weight_decay=cfg.weight_decay,
            foreach=True,
        )
        self.adv_loss = AdversarialLoss(
            self.discriminator,
            self.opt_d,
            loss_type="hinge",
            feature_matching=bool(cfg.lambda_feat),
        )
        self.tf_loss = TFMaskingLoss(**dict(cfg.tf_params)).to(self.device) if cfg.use_tf else None
        self.msspec_loss = MultiScaleMelSpectrogramLoss(**dict(cfg.msspec_params)).to(self.device)
        self.augmentations = Augmentations(
            sample_rate=model_cfg.sample_rate,
            enable_encodec=cfg.enable_encodec,
        )

        weights = {
            "adv": cfg.lambda_adv,
            "feat": cfg.lambda_feat,
            "l1": cfg.lambda_l1,
            "msspec": cfg.lambda_msspec,
            "tf": cfg.lambda_tf if cfg.use_tf else 0.0,
        }
        self.balancer = LossBalancer(
            weights,
            balance_grads=False,
            total_norm=cfg.balancer_total_norm,
            ema_decay=cfg.balancer_ema_decay,
        )
        self.bank = None
        self.val_bank = None
        self.step = 0
        self.edit_probs = torch.full((NUM_EDITS,), 1.0 / NUM_EDITS)
        self.start_time = time.time()
        self.config_hash = _config_hash(cfg)
        if cfg.val_bank_path:
            cuda_devices = (
                [torch.cuda.current_device()]
                if (self.device.startswith("cuda") and torch.cuda.is_available())
                else []
            )
            with torch.random.fork_rng(devices=cuda_devices):
                self.eval_model = XAttnMark(model_cfg).to(self.device)
            self.eval_model.load_state_dict(self.model.state_dict())
            self.eval_model.eval()
        else:
            self.eval_model = None
        self._log_file = None
        self._val_log_file = None
        self._metric_stream = None
        if cfg.bank_path:
            self.bank = BankData(cfg.bank_path, cfg.total_steps * cfg.batch_size, cfg.seed)
        if cfg.val_bank_path:
            self.val_bank = ValBank(cfg.val_bank_path)

    def _maybe_resume(self) -> bool:
        if not self.cfg.resume:
            return False
        ckpt_path = os.path.join(self.cfg.log_dir, "checkpoint_last.pt")
        if not os.path.exists(ckpt_path):
            return False
        state = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        if self.config_hash != state.get("config_hash"):
            raise ValueError("Resume config mismatch; use a separate log directory")
        self.model.load_state_dict(state["model"])
        self.ema.state = {k: v.to(self.device) for k, v in state["ema"].items()}
        self.discriminator.load_state_dict(state["discriminator"])
        self.opt_g.load_state_dict(state["opt_g"])
        self.opt_d.load_state_dict(state["opt_d"])
        self.balancer.ema = state.get("balancer_ema", {})
        self.edit_probs = state["edit_probs"].cpu()
        self.step = int(state["step"])
        if "rng" in state:
            _restore_rng_state(state["rng"])
        print(f"[resume] resumed from step {state['step']} -> next step {self.step}", flush=True)
        return True

    def _log(self, msg: str):
        print(msg, flush=True)
        if self._log_file is None:
            self._log_file = open(
                os.path.join(self.cfg.log_dir, "train.log"), "a", encoding="utf-8"
            )
            self._val_log_file = open(
                os.path.join(self.cfg.log_dir, "val_metrics.jsonl"), "a", encoding="utf-8"
            )
        self._log_file.write(msg + "\n")
        self._log_file.flush()

    def _log_metrics(self, metrics: Dict[str, Any]):
        if self._metric_stream is None:
            path = os.path.join(self.cfg.log_dir, "metrics.jsonl")
            self._metric_stream = open(path, "a", encoding="utf-8", buffering=1)
        self._metric_stream.write(json.dumps(metrics, default=str) + "\n")

    def _select_edit(self) -> str:
        return EDIT_NAMES[torch.multinomial(self.edit_probs, 1).item()]

    def _save(self, step: int):
        save_start = time.monotonic()
        state = {
            "step": step,
            "model": self.model.state_dict(),
            "ema": self.ema.state,
            "discriminator": self.discriminator.state_dict(),
            "opt_g": self.opt_g.state_dict(),
            "opt_d": self.opt_d.state_dict(),
            "balancer_ema": self.balancer.ema,
            "edit_probs": self.edit_probs,
            "rng": _rng_state(),
            "sampler": {
                "step": step,
                "seed": self.cfg.seed,
                "total_steps": self.cfg.total_steps,
                "batch_size": self.cfg.batch_size,
            },
            "config": self.cfg.to_dict(),
            "config_hash": self.config_hash,
        }
        last_path = os.path.join(self.cfg.log_dir, "checkpoint_last.pt")
        save_checkpoint(last_path, state)
        if step > 0:
            named = os.path.join(self.cfg.log_dir, f"checkpoint_{step:07d}.pt")
            try:
                os.link(last_path, named)
            except OSError:
                save_checkpoint(named, state)
            files = sorted(
                f
                for f in os.listdir(self.cfg.log_dir)
                if f.startswith("checkpoint_") and f.endswith(".pt") and f != "checkpoint_last.pt"
            )
            milestone_files = {f"checkpoint_{s:07d}.pt" for s in self.cfg.milestones}
            removable = [f for f in files if f not in milestone_files]
            if len(removable) > self.cfg.keep_last:
                for f in removable[: len(removable) - self.cfg.keep_last]:
                    try:
                        os.remove(os.path.join(self.cfg.log_dir, f))
                    except OSError:
                        pass
        self._log(
            f"[save] step {step} -> {last_path} elapsed={time.monotonic() - save_start:.2f}s"
        )

    def train(self):
        with ThreadPoolExecutor(max_workers=3) as pool:
            self._loop(pool)

    def _loop(self, pool: ThreadPoolExecutor):
        prefetch = os.getenv("XM_PREFETCH", "1" if self.device.startswith("cuda") else "0") == "1"
        overlap = os.getenv("XM_OVERLAP", "1") == "1"
        pending = deque()

        def load_batch(index: int) -> torch.Tensor:
            batch = self.bank.batch(index, self.cfg.batch_size)
            return batch.pin_memory() if self.device.startswith("cuda") else batch

        cfg = self.cfg
        if self.bank is None and not cfg.bank_path:
            raise ValueError("bank_path required")
        self._maybe_resume()
        self.model.train()
        self.discriminator.train()

        stop = min(cfg.total_steps, getattr(self, "trial_stop", cfg.total_steps))
        if prefetch:
            for idx in range(self.step, min(stop, self.step + 4)):
                pending.append(pool.submit(load_batch, idx))

        while self.step < stop:
            step = self.step
            iteration_start = time.perf_counter()
            self.balancer.probe = probe_at(step)
            finish_probe = None
            t0 = time.time()

            if prefetch:
                host = pending.popleft().result()
                if step + 4 < stop:
                    pending.append(pool.submit(load_batch, step + 4))
                x = host.to(self.device, non_blocking=True)
            else:
                x = self.bank.batch(step, cfg.batch_size).to(self.device)

            # Isolate each step's RNG from prior variable-length edits and restarts.
            torch.manual_seed(cfg.seed * 1000000 + step)

            msg = torch.randint(0, 2, (cfg.batch_size, self.model.cfg.nbits), device=self.device)
            if step < 16 or step % 100 == 0:
                self.fingerprint = {
                    k: hashlib.sha256(v.detach().cpu().numpy().tobytes()).hexdigest()[:16]
                    for k, v in (("batch_hash", x), ("message_hash", msg))
                }
            else:
                self.fingerprint = {}

            wm, msg = self.model.generator.get_watermark(x, msg)
            self.check_wave(wm, step)
            wave = x + wm
            # Separate leaf gradients avoid two generator VJPs while keeping the
            # detector's direct gradient into the shared embedding table.
            y_wm = wave.detach().requires_grad_()

            edit = self._select_edit()
            job = None
            if overlap and edit in ("aac", "mp3"):
                raw = torch.cat([x, y_wm.detach()]).cpu()
                job = pool.submit(self.augmentations.apply_audio_edit, edit, raw)

            self.discriminator.train()
            gan = cfg.lambda_adv > 0
            zero = x.new_zeros(())
            d_loss = self.adv_loss.train_adv(y_wm, x) if gan else zero

            quality_wave = wave.detach().requires_grad_()
            balanced: Dict[str, torch.Tensor] = {}
            if gan:
                adv, feat = self.adv_loss(quality_wave, x)
                balanced["adv"] = adv
                if cfg.lambda_feat:
                    balanced["feat"] = feat
            balanced["l1"] = F.l1_loss(quality_wave, x)
            if cfg.lambda_msspec > 0:
                balanced["msspec"] = self.msspec_loss(quality_wave, x)
            if self.tf_loss is not None:
                balanced["tf"] = self.tf_loss(quality_wave, x)

            self.balancer.balance_grads = step >= cfg.quality_balance_step
            eff_loss = self.balancer.backward(balanced, quality_wave)
            logged = {k: value.detach() for k, value in balanced.items()}
            adv_loss = logged.get("adv", zero)
            feat_loss = logged.get("feat", zero)
            l1_loss = logged["l1"]
            msspec_loss = logged.get("msspec", zero)

            if job is not None:
                aug_y, encoded = job.result().to(self.device).chunk(2)
                aug_y_wm = y_wm + (encoded - y_wm.detach())
            else:
                aug_y, aug_y_wm, _ = self.augmentations.apply_pair(edit, x, y_wm)

            both = self.model.detector(torch.cat((aug_y_wm, aug_y)))
            pos, neg = both["detection_prob"].chunk(2)
            pos_out = {"detection_prob": pos, "msg_logits": both["msg_logits"][: len(pos)]}
            neg_out = {"detection_prob": neg}
            del both

            det_loss = sample_detection_loss(pos_out, neg_out)
            msg_loss = message_loss_eq1(pos_out["msg_logits"], msg)
            det_term = cfg.lambda_detect * det_loss
            msg_term = cfg.lambda_message * msg_loss
            wm_loss = det_term + msg_term

            def _gnorm(loss: torch.Tensor) -> float:
                (g,) = torch.autograd.grad(loss, [y_wm], retain_graph=True, allow_unused=True)
                if g is None:
                    return 0.0
                if g.dim() > 1:
                    return float(g.norm(dim=tuple(range(1, g.dim())), p=2).mean())
                return float(g.norm(p=2))

            det_gnorm = msg_gnorm = None
            if self.balancer.probe or step % cfg.log_every == 0:
                det_gnorm = _gnorm(det_term)
                msg_gnorm = _gnorm(msg_term)
                y_wm.grad = None

            self.opt_g.zero_grad(set_to_none=True)
            wm_loss.backward()
            if y_wm.grad is None or quality_wave.grad is None:
                raise RuntimeError("Disconnected watermark or quality gradient")
            if y_wm.grad.dim() > 1:
                wm_gnorm = float(y_wm.grad.norm(dim=tuple(range(1, y_wm.grad.dim())), p=2).mean())
            else:
                wm_gnorm = float(y_wm.grad.norm(p=2))

            if self.balancer.probe:
                from .probe import describe

                finish_probe = describe(self.model, wave, y_wm.grad, quality_wave.grad)
            grad, policy_metrics = combine(y_wm.grad, quality_wave.grad, wm_gnorm)
            wave.backward(grad)

            if not torch.isfinite(wm_loss.detach() + eff_loss.detach() + d_loss.detach()):
                raise FloatingPointError(f"Nonfinite loss at {step}")
            self.opt_g.step()
            if finish_probe:
                policy_metrics.update(parameter_probe=finish_probe(), **self.balancer.instant)
                del finish_probe
            self.ema.update(self.model)

            with torch.no_grad():
                residual = y_wm - x
                residual_rms = residual.pow(2).mean().sqrt()
                sig_p = x.pow(2).mean(dim=(1, 2))
                res_p = residual.pow(2).mean(dim=(1, 2)) + 1e-12
                valid_power = sig_p > 0
                silent = (~valid_power).sum()
                snrs = 10.0 * torch.log10(sig_p / res_p)
                si_snr_db = snrs.masked_fill(~valid_power, 0.0).sum() / valid_power.sum().clamp_min(1)

            def scalar(v):
                return v.detach() if torch.is_tensor(v) else float(v)

            metrics = {
                "step": step,
                "edit": edit,
                "lr": self.opt_g.param_groups[0]["lr"],
                "d_loss": scalar(d_loss.detach()),
                "det_loss": scalar(det_loss.detach()),
                "msg_loss": scalar(msg_loss.detach()),
                "wm_loss": scalar(wm_loss.detach()),
                "adv": scalar(adv_loss.detach()),
                "feat": scalar(feat_loss.detach()),
                "l1": scalar(l1_loss.detach()),
                "msspec": scalar(msspec_loss.detach()),
                "tf": scalar(logged["tf"].detach()) if "tf" in logged else 0.0,
                **policy_metrics,
                "g_eff": scalar(eff_loss.detach()),
                "balance": bool(self.balancer.balance_grads),
                "wm_gnorm": wm_gnorm,
                "det_gnorm": det_gnorm,
                "msg_gnorm": msg_gnorm,
                "tf_maskee_fraction": scalar(getattr(self.tf_loss, "last_maskee_fraction", 0.0))
                if self.tf_loss is not None
                else 0.0,
                "tf_mean_lambda": scalar(getattr(self.tf_loss, "last_mean_lambda", 0.0))
                if self.tf_loss is not None
                else 0.0,
                "snr_db": si_snr_db,
                "silent_rows": silent,
                "overload": scalar((wave.abs() > 1).float().mean()),
                "residual_dc": scalar(residual.mean()),
                "residual_ac_rms": scalar(residual.var(dim=-1, unbiased=False).mean().sqrt()),
                "residual_rms": residual_rms,
                "sec": time.time() - t0,
                "max_mem_gb": (torch.cuda.max_memory_allocated() / 1e9)
                if torch.cuda.is_available()
                else 0.0,
            }
            keys = [k for k, v in metrics.items() if torch.is_tensor(v) and v.is_cuda]
            if keys:
                metrics.update(
                    zip(keys, torch.stack([metrics[k].detach().float().reshape(()) for k in keys]).tolist())
                )
            for k, v in metrics.items():
                if torch.is_tensor(v):
                    metrics[k] = float(v)
            metrics["silent_rows"] = int(metrics["silent_rows"])
            if metrics["silent_rows"] == len(x):
                metrics["snr_db"] = None
            metrics["sec"] = time.time() - t0
            for _name, _val in self.balancer.ema.items():
                metrics[f"bal_ema_{_name}"] = float(_val)
                metrics[f"wm_qratio_{_name}"] = float(_val) / max(1e-12, wm_gnorm)
            metrics.update(self.fingerprint)
            metrics["edit_probability"] = float(self.edit_probs[EDIT_NAMES.index(edit)])
            for name, factor in self.balancer.scales.items():
                metrics["applied_weight_" + name] = factor * metrics["applied_q_scale"]
            if not all(math.isfinite(v) for v in metrics.values() if isinstance(v, float)):
                raise FloatingPointError(f"Nonfinite training metrics at step {step}")
            metrics["wall_sec"] = time.perf_counter() - iteration_start
            self._log_metrics(metrics)

            if step % cfg.log_every == 0:
                self._log(
                    f"[step {step}] edit={edit} lr={metrics['lr']:.2e} d={metrics['d_loss']:.3f} "
                    f"det={metrics['det_loss']:.3f} msg={metrics['msg_loss']:.3f} "
                    f"adv={metrics['adv']:.3f} l1={metrics['l1']:.4f} ms={metrics['msspec']:.4f} "
                    f"tf={metrics['tf']:.3f} sec={metrics['sec']:.3f}"
                )

            if self.val_bank is not None and monitor_at(step + 1):
                saved_random = (random.getstate(), np.random.get_state())
                val_start = time.monotonic()
                self._log(f"[val start] step={step + 1}")
                cuda_devices = (
                    [torch.cuda.current_device()]
                    if (self.device.startswith("cuda") and torch.cuda.is_available())
                    else []
                )
                with torch.random.fork_rng(devices=cuda_devices):
                    torch.manual_seed(cfg.seed + step + 1)
                    if self.eval_model is not None:
                        self.eval_model.load_state_dict(self.ema.state, strict=True)
                        self.eval_model.to(self.device).eval()
                        target_model = self.eval_model
                    else:
                        target_model = self.model
                    accs = evaluate_edit_accuracy(
                        target_model,
                        self.val_bank,
                        cfg.batch_size,
                        cfg.val_per_edit,
                        self.device,
                        self.augmentations,
                        seed=cfg.seed,
                    )
                    monitor_accs = None
                    if cfg.monitor_per_edit > 0:
                        monitor_accs = evaluate_edit_accuracy(
                            target_model,
                            self.val_bank,
                            cfg.batch_size,
                            cfg.monitor_per_edit,
                            self.device,
                            self.augmentations,
                            seed=cfg.seed + 100000 + step + 1,
                            sample_offset=cfg.val_per_edit,
                        )
                random.setstate(saved_random[0])
                np.random.set_state(saved_random[1])
                self._log(f"[validation+monitor] elapsed={time.monotonic() - val_start:.2f}s")
                if (step + 1) % cfg.edit_update_every == 0:
                    self.edit_probs = update_edit_probs(accs)
                with open(
                    os.path.join(cfg.log_dir, "val_metrics.jsonl"), "a", encoding="utf-8"
                ) as f:
                    f.write(
                        json.dumps(
                            {
                                "step": step + 1,
                                "accs": accs,
                                "edit_probs": self.edit_probs.tolist(),
                            }
                        )
                        + "\n"
                    )
                self._log(
                    f"[val step {step + 1}] mean_bit={np.mean([v['bit_acc'] for v in accs.values()]):.4f} "
                    f"mean_det={np.mean([v['det_acc'] for v in accs.values()]):.4f} "
                    f"mean_attr={np.mean([v['attr_acc'] for v in accs.values()]):.4f}"
                )
                if monitor_accs is not None:
                    with open(
                        os.path.join(cfg.log_dir, "monitor_metrics.jsonl"), "a", encoding="utf-8"
                    ) as f:
                        f.write(json.dumps({"step": step + 1, "accs": monitor_accs}) + "\n")
                    self._log(
                        f"[monitor step {step + 1}] mean_bit={np.mean([v['bit_acc'] for v in monitor_accs.values()]):.4f} "
                        f"mean_det={np.mean([v['det_acc'] for v in monitor_accs.values()]):.4f} "
                        f"mean_attr={np.mean([v['attr_acc'] for v in monitor_accs.values()]):.4f}"
                    )
                if step + 1 == 10000 and monitor_accs:
                    bit = float(np.mean([v["bit_acc"] for v in monitor_accs.values()]))
                    det = float(np.mean([v["det_acc"] for v in monitor_accs.values()]))
                    fixed = Path(cfg.log_dir) / "fixed.jsonl"
                    pair = None
                    if fixed.exists():
                        pair = json.loads(fixed.read_text().splitlines()[-1]).get("paired_bit")
                    warning = bool(bit <= 0.55 and (det <= 0.55 or (pair is not None and pair <= 0.55)))
                    write(
                        Path(cfg.log_dir) / "health_10k.json",
                        dict(bit=bit, det=det, paired=pair, warning=warning),
                    )
                    self._log(
                        f"[10k health] bit={bit:.4f} det={det:.4f} paired={pair} warning={warning}"
                    )
                self.model.train()
                self.discriminator.train()

            if step + 1 == 250 or (step + 1) % cfg.save_every == 0 or (step + 1) == stop:
                self._save(step + 1)
            self.step += 1

        self._log(f"[done] stopped at step {self.step}")
