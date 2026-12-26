"""CLI entry point for training the 73k full model and its four matched ablations."""
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import torchaudio

from .common import ARMS, write
from .init_utils import initialize, shared_hash
from .schedule import fixed_at
from .training import TrainConfig, Trainer, evaluate_edit_accuracy


def config(root: Path, arm: str) -> TrainConfig:
    if arm not in ARMS:
        raise ValueError(arm)
    cfg = TrainConfig.from_dict(json.loads(Path("configs/paper_73k.json").read_text(encoding="utf-8")))
    cfg.log_dir = str(root / arm)
    if (
        [
            cfg.lambda_tf,
            cfg.lambda_adv,
            cfg.lambda_l1,
            cfg.lambda_msspec,
            cfg.lambda_detect,
            cfg.lambda_message,
            cfg.lambda_feat,
        ]
        != [1, 1, 0.1, 2, 10, 10, 1]
        or not cfg.use_tf
        or cfg.tf_params["reduction"] != "sum"
        or cfg.tf_params["loss_scale"] != 1
        or not cfg.tf_params["cover_mel_edges"]
        or not cfg.msspec_params["cover_mel_edges"]
        or not cfg.model["equal_phase_init"]
        or cfg.quality_policy != "paper_final_v1"
    ):
        raise ValueError("Unexpected primary loss or model configuration")
    if (
        cfg.quality_balance_step != 59000
        or cfg.total_steps != 73000
        or cfg.batch_size != 16
        or cfg.lr != 1e-5
        or tuple(cfg.betas) != (0.4, 0.9)
        or cfg.ema_decay != 0.99
        or cfg.seed != 119
    ):
        raise ValueError("Unexpected recipe")
    if arm == "no_tf":
        cfg.use_tf = False
        cfg.lambda_tf = 0.0
    elif arm == "no_gamma":
        cfg.tf_params["adaptive_gamma"] = False
    elif arm == "no_temporal":
        cfg.model["message_conditioning"] = "mean_repeat"
    elif arm == "no_crossattn":
        cfg.model["message_head"] = "linear"
    return cfg


def record(path: Path, obj, append: bool = False):
    with path.open("a" if append else "w", encoding="utf-8") as f:
        print(json.dumps(obj, allow_nan=False), file=f)


@torch.no_grad()
def observe(trainer: Trainer, step: int):
    if trainer.cfg.model["message_head"] == "linear":
        return
    model = trainer.eval_model
    model.load_state_dict(trainer.ema.state, strict=True)
    model.eval()
    x = trainer.val_bank.get(np.arange(384, 448)).to(trainer.device)
    bits = torch.from_numpy(np.random.default_rng(119).integers(2, size=(64, 16))).to(
        trainer.device
    )
    det = model.detector
    att, scale, logits, wm = [], [], [], []
    det.observe = True
    try:
        for a, b in zip(x.split(16), bits.split(16)):
            w = model.generator.get_watermark(a, b)[0]
            wm.append(w)
            logits.append(det(a + w)["msg_logits"])
            p, q = det.observation
            att.append(p)
            scale.append(q)
    finally:
        det.observe = False
        det.observation = None
    w = torch.cat(wm)
    p = torch.cat(att)
    s = torch.cat(scale)
    l = torch.cat(logits)

    neg, pos, flipped, change, frame, pool = [], [], [], [], [], []
    for a, b, c in zip(x.split(16), bits.split(16), w.split(16)):
        v = model.generator.get_watermark(a, 1 - b)[0]
        clean = det(a)
        marked = det(a + c)
        neg.append(clean["detection_prob"])
        pos.append(marked["detection_prob"])
        delta = marked["det_logits"] - clean["det_logits"]
        contrast = delta[:, 1] - delta[:, 0]
        frame.append(contrast.square().mean(-1))
        pool.append(contrast.mean(-1).square())
        flipped.append(det(a + v)["msg_logits"])
        change.append(v - c)
    neg = torch.cat(neg)
    pos = torch.cat(pos)
    flipped = torch.cat(flipped)
    delta = pos[:, None] - neg[None, :]
    tpr = (pos > 0.5).float().mean().item()
    tnr = (neg <= 0.5).float().mean().item()
    peak = p.amax(-1)
    entropy = -(p * p.clamp_min(1e-20).log()).sum(-1)
    spectrum = torch.fft.rfft(w).abs().square().sum((0, 1))
    centered = lambda v: v - v.mean(-1, keepdim=True)
    ref = centered(x)
    est = centered(x + w)
    proj = (ref * est).sum(-1, keepdim=True) / ref.square().sum(-1, keepdim=True).clamp_min(1e-12) * ref
    valid = ref.square().mean(-1) > 1e-10
    sisnr = 10 * torch.log10(
        proj.square().sum(-1).clamp_min(1e-12) / (est - proj).square().sum(-1).clamp_min(1e-12)
    )
    active = (l.amax(0) > 0) & (l.amin(0) <= 0)
    out = dict(
        step=step,
        frame_delta=torch.cat(frame).mean().sqrt().item(),
        pooled_delta=torch.cat(pool).mean().sqrt().item(),
        bit_accuracy=((l > 0) == bits).float().mean().item(),
        bit_per_position=((l > 0) == bits).float().mean(0).tolist(),
        active_bits=active.sum().item(),
        logits=l.tolist(),
        targets=bits.tolist(),
        attention_entropy=entropy.mean(0).tolist(),
        max_probability=peak.mean(0).tolist(),
        attention_mean=p.mean(0).tolist(),
        raw_score_rms=s.mean().item(),
        raw_over_two=(s > 2).float().mean().item(),
        saturated=(peak > 0.999).float().mean().item(),
        rms=w.square().mean().sqrt().item(),
        peak=w.abs().max().item(),
        overload=((x + w).abs() > 1).float().mean().item(),
        high7900=(spectrum[7900:].sum() / spectrum.sum().clamp_min(1e-20)).item(),
        peak_hz=spectrum.argmax().item(),
        snr_db=(10 * torch.log10((x.square().mean(-1) + 1e-12) / (w.square().mean(-1) + 1e-12)))
        .mean()
        .item(),
        si_snr_db=float(sisnr[valid].mean()) if valid.any() else None,
        si_valid=int(valid.sum()),
        low20=float(spectrum[:21].sum() / spectrum.sum().clamp_min(1e-20)),
        near4000=float(spectrum[3950:4051].sum() / spectrum.sum().clamp_min(1e-20)),
        clean_tpr=tpr,
        clean_tnr=tnr,
        clean_det=(tpr + tnr) / 2,
        auc=((delta > 0).float() + 0.5 * (delta == 0).float()).mean().item(),
        probability_gap=(pos - neg).mean().item(),
        paired_bit=(((l > 0) == bits).float() + ((flipped > 0) == (1 - bits)).float()).mean().item()
        / 2,
        bit_flip_rate=((flipped > 0) != (l > 0)).float().mean().item(),
        paired_margin=((l - flipped) * (2 * bits - 1)).mean().item() / 2,
        distinct=int(torch.unique((l > 0).int(), dim=0).size(0)),
        changed_rms=torch.cat(change).square().mean().sqrt().item(),
    )
    folder = Path(trainer.cfg.log_dir)
    if step == 0:
        if not (folder / "monitor_zero.json").exists():
            saved = (random.getstate(), np.random.get_state())
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                torch.manual_seed(trainer.cfg.seed)
                scores = evaluate_edit_accuracy(
                    model,
                    trainer.val_bank,
                    trainer.cfg.batch_size,
                    trainer.cfg.monitor_per_edit,
                    trainer.device,
                    trainer.augmentations,
                    seed=trainer.cfg.seed + 100000,
                    sample_offset=trainer.cfg.val_per_edit,
                )
            random.setstate(saved[0])
            np.random.set_state(saved[1])
            write(folder / "monitor_zero.json", dict(step=0, accs=scores))
        z = model.generator.decoder(torch.zeros(2, 32, 50, device=trainer.device))
        out["zero_latent_peak"] = z.abs().max().item()
        if trainer.cfg.model.get("equal_phase_init") and out["zero_latent_peak"] > 1e-6:
            raise RuntimeError("Decoder zero-input check failed")
    record(folder / "fixed.jsonl", out, True)
    print(
        f"[fixed {step}] det={out['clean_det']:.4f} paired={out['paired_bit']:.4f} "
        f"bit={out['bit_accuracy']:.4f} active={out['active_bits']} "
        f"rms={out['rms']:.6f} snr={out['snr_db']:.2f} high7900={out['high7900']:.4f} "
        f"saturated={out['saturated']:.4f}",
        flush=True,
    )


def trim_logs(dst: Path, step: int):
    for name in ("metrics", "fixed", "monitor_metrics", "val_metrics"):
        path = dst / (name + ".jsonl")
        if not path.exists():
            continue
        tmp = path.with_suffix(".partial")
        with path.open(encoding="utf-8") as inp, tmp.open("w", encoding="utf-8") as out:
            for line in inp:
                try:
                    index = json.loads(line)["step"]
                except json.JSONDecodeError:
                    continue
                if index < step or (index == step and name in ("monitor_metrics", "val_metrics")):
                    print(line.strip(), file=out)
        os.replace(tmp, path)


def run(root: Path, arm: str, stop: int):
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected exactly one visible CUDA device")
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    os.environ.update(XM_PREFETCH="1", XM_OVERLAP="1", XM_CODEC_CHUNK="32")
    cfg = config(root, arm)
    dst = Path(cfg.log_dir)
    if (dst / "metrics.jsonl").exists() and not (dst / "checkpoint_last.pt").exists():
        if (dst / "complete.json").exists() or any(dst.glob("checkpoint_*.pt")):
            raise RuntimeError(f"Missing last checkpoint in {dst}; restore it first")
        preserved = dst.with_name(arm + "-interrupted-" + str(time.time_ns()))
        dst.rename(preserved)
        print("Partial run without checkpoint preserved in", preserved, flush=True)
    dst.mkdir(parents=True, exist_ok=True)
    if arm not in ARMS or not 1 <= stop <= 73000:
        raise ValueError("Invalid trial arm or stop")
    if (dst / "config.json").exists() and json.loads((dst / "config.json").read_text()) != cfg.to_dict():
        raise RuntimeError("Config mismatch")

    trainer = Trainer(cfg, device="cuda")
    diagnostic = initialize(trainer, arm)
    record(dst / "initial.json", diagnostic)

    def check_wave(wm, step):
        trainer.wave_rms = float(wm.detach().square().mean().sqrt())
        if not trainer.wave_rms <= 4:
            record(dst / "abort.json", dict(step=step, rms=str(trainer.wave_rms)))
            raise FloatingPointError(f"Runaway watermark at {step}, RMS={trainer.wave_rms}")

    trainer.check_wave = check_wave
    trainer.trial_stop = stop
    record(dst / "config.json", cfg.to_dict())
    record(
        dst / "runtime.json",
        dict(
            arm=arm,
            parameters=sum(p.numel() for p in trainer.model.parameters()),
            torch=torch.__version__,
            torchaudio=torchaudio.__version__,
            cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(),
            device=os.environ["CUDA_VISIBLE_DEVICES"],
            cudnn_tf32=torch.backends.cudnn.allow_tf32,
            matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
            shared_init=shared_hash(trainer.model),
            disc_init=hashlib.sha256(
                b"".join(v.cpu().numpy().tobytes() for v in trainer.discriminator.state_dict().values())
            ).hexdigest(),
            init_hash=hashlib.sha256(
                b"".join(v.cpu().numpy().tobytes() for v in trainer.model.state_dict().values())
            ).hexdigest(),
        ),
    )

    resume = trainer._maybe_resume
    progress = {}

    def begin():
        resumed = resume()
        if not resumed and (dst / "metrics.jsonl").exists():
            raise RuntimeError("Existing run without checkpoint; refusing restart")
        if trainer.step > stop:
            raise ValueError("Trial already past requested step")
        if resumed:
            trim_logs(dst, trainer.step)
            if (dst / "abort.json").exists():
                (dst / "abort.json").rename(dst / ("old_abort_" + str(time.time_ns()) + ".json"))
        progress.update(start=trainer.step, when=time.monotonic())
        observe(trainer, trainer.step)
        return resumed

    trainer._maybe_resume = begin
    window = []
    log_metrics = trainer._log_metrics

    def metrics(m):
        log_metrics(m)
        step = m["step"] + 1
        window.append(float(m["wall_sec"]))
        if step % 100 == 0 or step == stop:
            avg = (time.monotonic() - progress["when"]) / (step - progress["start"])
            write(
                dst / "performance.json",
                dict(
                    step=step,
                    session_start=progress["start"],
                    session_seconds_per_step=avg,
                    eta_train_hours=(stop - step) * avg / 3600,
                    window_steps=len(window),
                    step_p50_p95_sec=np.percentile(window, [50, 95]).tolist(),
                    peak_allocated_gb=m["max_mem_gb"],
                ),
            )
            window.clear()
        if fixed_at(step) or step == stop:
            observe(trainer, step)
        if step % 100 == 0 or step == stop:
            avg = (time.monotonic() - progress["when"]) / (step - progress["start"])
            print(f"[ETA] {arm} {step}/{stop} {(stop - step) * avg / 60:.1f} min", flush=True)

    trainer._log_metrics = metrics
    try:
        trainer.train()
    finally:
        for key in ("_log_file", "_val_log_file", "_metric_stream"):
            f = getattr(trainer, key, None)
            if f is not None:
                f.close()
    if trainer.step != stop:
        raise RuntimeError(f"Stopped at {trainer.step}, expected {stop}")
    if stop == 73000:
        with torch.no_grad():
            trainer.eval_model.load_state_dict(trainer.ema.state, strict=True)
            trainer.eval_model.eval()
            sample = trainer.val_bank.get(np.arange(384, 386)).to(trainer.device)
            bits = torch.tensor([[0, 1] * 8, [1, 0] * 8], device=trainer.device)
            w = trainer.eval_model.generator.get_watermark(sample, bits)[0]
            o = trainer.eval_model.detector(sample + w)
            write(
                dst / "ema_probe.json",
                dict(
                    logits=o["msg_logits"].tolist(),
                    det=o["detection_prob"].tolist(),
                    samples=w[:, 0, ::2000].tolist(),
                ),
            )
    write(dst / "complete.json", dict(step=trainer.step))


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]))
