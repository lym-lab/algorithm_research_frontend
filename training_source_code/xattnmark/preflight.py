"""Verify imports, gradient paths, edits, and 59k save/resume without touching a real run."""
import gc
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch

from . import augmentations as aug
from . import evaluate, init_utils, losses, model, speed_search, supplement_runner, train, training
from .codec import compress_group
from .common import write
from .examples import penalty
from .supplement_plan import units


def close(trainer):
    for k in ("_log_file", "_val_log_file", "_metric_stream"):
        f = getattr(trainer, k, None)
        if f is not None:
            f.close()


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def fingerprints(trainer):
    return [init_utils.shared_hash(trainer.model), init_utils.fingerprint(trainer.discriminator)]


def _has_encodec_weights():
    pkg_root = Path(__file__).resolve().parents[1]
    return any(
        (p / "encodec_24khz-d7cc33bc.th").is_file()
        for p in (pkg_root / "weights", pkg_root.parent / "weights")
    )


def graph(trainer, arm, device):
    m = trainer.model
    det = m.detector
    require(hasattr(det, "embedding") == (arm != "no_crossattn"), "table path")
    require((m.generator.W_M is None) == (arm == "no_temporal"), "modulation")
    require((trainer.tf_loss is None) == (arm == "no_tf"), "TF switch")
    if trainer.tf_loss is not None:
        require(bool((trainer.tf_loss.radius == 3).all()) == (arm == "no_gamma"), "gamma radius")
    if arm == "no_crossattn":
        require(not set(m.generator.parameters()).intersection(det.parameters()), "shared table leak")
        require(not any(hasattr(det, k) for k in ("W_dem", "W_dec", "W_Q", "W_K", "W_V")), "decoder remains")
    h = torch.randn(2, 32, 16000, device=device)
    det.message_head(h).sum().backward()
    g = m.embedding.table.weight.grad
    require((g is not None and g.abs().sum().item() > 0) == (arm != "no_crossattn"), "word table gradient")
    m.zero_grad(set_to_none=True)


def gradients(trainer, x):
    m = trainer.model
    bits = torch.randint(2, (len(x), 16), device=x.device)
    w = m.generator.get_watermark(x, bits)[0]

    def task(y):
        r = m.detector(y)
        return r["detection_prob"].mean() + r["msg_logits"].square().mean()

    y = x + w
    (task(y) + w.square().mean()).backward()
    direct = {k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None}
    m.zero_grad(set_to_none=True)

    y = x + m.generator.get_watermark(x, bits)[0]
    a = y.detach().requires_grad_()
    b = y.detach().requires_grad_()
    task(a).backward()
    (b - x).square().mean().backward()
    y.backward(a.grad + b.grad)
    for k, p in m.named_parameters():
        if k in direct:
            torch.testing.assert_close(p.grad, direct[k], atol=3e-6, rtol=3e-4)
        else:
            require(p.grad is None, k)
    m.zero_grad(set_to_none=True)


def inputs(trainer, x, local):
    has_encodec = aug.encodec_lib is not None and (not local or _has_encodec_weights())
    result = {}
    for edit in aug.EDIT_NAMES:
        if edit == "encodec" and local and not has_encodec:
            continue
        y = (x + 0.001).detach().requires_grad_()
        a, b, _ = trainer.augmentations.apply_pair(edit, x, y)
        require(a.shape == b.shape == x.shape and torch.isfinite(a).all() and torch.isfinite(b).all(), edit)
        b.mean().backward()
        require(y.grad is not None and torch.isfinite(y.grad).all(), edit + " gradient")
        result[edit] = float(b.std())
    rates = {}
    clips = torch.from_numpy(np.load(evaluate.TEST)[:3].astype(np.float32)).unsqueeze(1) / 32768
    for fmt in ("aac", "mp3"):
        z = torch.zeros(3, 1, 16000)
        z[0, 0, 15500] = 0.8
        z[2, 0, 6000] = 0.8
        dec = aug.ffmpeg_compress(z, 16000, fmt)
        require(
            dec[0].abs().argmax() == 15500 and dec[2].abs().argmax() == 6000 and dec[1].abs().max() < 1e-6,
            fmt + " delay or crosstalk",
        )
        for br in [12, 24, 32, 64, 128, 256]:
            sizes = []
            require(torch.isfinite(compress_group(clips, 16000, fmt, f"{br}k", sizes)).all(), fmt)
            rates[f"{fmt}_{br}"] = float(np.mean(sizes) * 8 / 5000)
    print("Actual 5s file rates incl container kbps", rates, flush=True)
    trainer.file_rates = rates
    torch.testing.assert_close(
        aug.pink(torch.zeros_like(x)).std(-1, unbiased=False),
        torch.full_like(x[:, :, 0], 0.01),
        rtol=1e-5,
        atol=1e-7,
    )
    pulse = torch.zeros_like(x[:1])
    pulse[..., 6000] = 1
    for rate in [0.8, 1.25]:
        inv = speed_search.stretch(speed_search.stretch(pulse, rate), 1 / rate)
        require(abs(int(inv.abs().argmax()) - 6000) <= 1, "inverse rate")
    if has_encodec:
        test = supplement_runner.Strength(device=x.device)
        for n in [2, 4, 8, 16, 32]:
            test.value = n
            test.apply_audio_edit("encodec", x)
    return result, has_encodec


def run(run_dir: Path, local: bool = False):
    device = "cpu" if local else "cuda"
    if not local:
        require(torch.cuda.device_count() == 1, "expected one visible GPU")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    os.environ.update(XM_PREFETCH="0" if local else "1", XM_OVERLAP="1")
    require(len(set(units())) == 137, "schedule")
    modules = [model, training, aug, losses, evaluate]
    paths = [str(Path(m.__file__).resolve().relative_to(Path.cwd().resolve())) for m in modules]
    print(paths, flush=True)
    report = {
        "paths": paths,
        "device": device,
        "torch": torch.__version__,
        "ffmpeg": subprocess.check_output(["ffmpeg", "-version"]).decode(errors="replace").splitlines()[0],
    }
    if not local:
        report["gpu"] = torch.cuda.get_device_name()
    with tempfile.TemporaryDirectory(dir=run_dir) as td:
        root = Path(td)
        if local:
            np.save(root / "test.npy", np.load(evaluate.TEST).reshape(-1, 16000))

        def build(arm):
            cfg = train.config(root, arm)
            if local:
                cfg.bank_path = cfg.val_bank_path = str(root / "test.npy")
                cfg.batch_size = 2
            t = training.Trainer(cfg, device)
            init_utils.initialize(t, arm)
            return t

        for arm in ["no_temporal", "no_gamma", "no_tf", "no_crossattn", "full"]:
            t = build(arm)
            require(report.setdefault("shared", fingerprints(t)) == fingerprints(t), arm + " mismatch")
            graph(t, arm, device)
            print(arm, "init OK", flush=True)
            if arm != "full":
                del t
        x = t.val_bank.get(np.arange(2)).to(device)
        require(x.shape == (2, 1, 16000), "validation")
        gradients(t, x)
        report["edits"], has_encodec = inputs(t, x, local)
        if local and not has_encodec:
            report["encodec_skipped"] = "missing local offline weights/encodec_24khz-d7cc33bc.th"
        report["codec_file_kbps"] = t.file_rates
        penalty(t.tf_loss, x, x + 0.001)

        t.step = 58999
        t.trial_stop = 59000
        t.check_wave = lambda w, i: None
        t._select_edit = lambda: "identity"
        logs = []
        t._log_metrics = logs.append
        original = training.monitor_at
        training.monitor_at = lambda i: False
        try:
            t.train()
            close(t)
            expected = init_utils.fingerprint(t.model)
            del t
            gc.collect()
            t = build("full")
            t.trial_stop = 59001
            t._select_edit = lambda: "aac"
            t.check_wave = lambda w, i: None
            t._log_metrics = logs.append
            resume = t._maybe_resume

            def restore():
                ok = resume()
                require(ok and t.step == 59000 and init_utils.fingerprint(t.model) == expected, "restart")
                return ok

            t._maybe_resume = restore
            t.train()
            close(t)
            require([r["balance"] for r in logs] == [False, True] and t.step == 59001, "59k switch")
            t.eval_model.load_state_dict(t.ema.state, strict=True)
        finally:
            training.monitor_at = original
        report["resume"] = True
        del resume, t
        gc.collect()
    write(run_dir / "preflight.json", report)
    print("PREFLIGHT OK", flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]), "--local" in sys.argv)
