import argparse
import json
from pathlib import Path
import random
import time

import torch
from torch.utils.checkpoint import checkpoint
from torch.nn import functional as F
from audio_data import files, read, segment, synth, message, metrics
from model import Watermark, dwt, idwt, distortion


def update(net, x, msg, opt, adv_opt, noise, use_adv, recompute=False):
    def run(module, *args):
        if recompute:
            return checkpoint(module, *args, use_reentrant=False)
        return module(*args)

    opt.zero_grad(set_to_none=True)
    low, high = dwt(x)
    marked = run(net.encoder, low, msg)
    y = idwt(marked, high)
    pred = run(net.extract, distortion(y, noise))
    le, ld = F.mse_loss(marked, low), F.mse_loss(pred, msg)
    la = x.new_zeros(())
    if use_adv:
        ad = net.adversary
        ad.requires_grad_(True)
        adv_opt.zero_grad(set_to_none=True)
        # Independent binary classifier update; logits for numerical stability.
        real, fake = run(ad, low), run(ad, marked.detach())
        disc = .5 * (F.softplus(-real).mean() + F.softplus(fake).mean())
        disc.backward()
        adv_opt.step()
        ad.requires_grad_(False)
        # log(1 - sigmoid(z)), equation 6.
        la = -F.softplus(run(ad, marked)).mean()
    loss = 150 * le + ld + .01 * la
    loss.backward()
    torch.nn.utils.clip_grad_norm_(opt.param_groups[0]["params"], 5., error_if_nonfinite=True)
    opt.step()
    return dict(loss=loss.item(), LE=le.item(), LD=ld.item(), LA=la.item())


@torch.inference_mode()
def validate(net, paths, samples, device, seed):
    # Use the same independent bits for each validation round.
    net.eval()
    rows = []
    rng = torch.Generator().manual_seed(seed)
    for path in paths:
        x = segment(read(path), samples).to(device)
        msg = (torch.randint(2, (1, 100), generator=rng).float()*2-1).to(device)
        y = net.embed(x, msg).clamp(-1, 1)
        rows.append(metrics(x, y, msg, net.extract(y)))
    net.train()
    return {k: sum(r[k] for r in rows)/len(rows) for k in rows[0]}


def main():
    p = argparse.ArgumentParser()
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--data")
    src.add_argument("--synthetic", action="store_true")
    p.add_argument("--validation")
    p.add_argument("--interval", type=int, default=250)
    p.add_argument("--samples", type=int, default=10000)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--recompute", action="store_true")
    p.add_argument("--warmup", type=int, default=30)
    p.add_argument("--seed", type=int, default=74)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    if a.samples < 2000 or a.samples % 200 or min(a.steps, a.batch)<1 or a.warmup<0:
        p.error("samples must be >=2000 and divisible by 200; batch and steps positive")
    torch.set_num_threads(4)
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    paths = files(a.data) if a.data else []
    if a.interval < 1:
        p.error("interval must be positive")
    validation = files(a.validation) if a.validation else []
    if {p.resolve() for p in validation} & {p.resolve() for p in paths}:
        p.error("Training and validation overlap")
    best = -1.
    pool = []
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    (out/"config.json").write_text(json.dumps(vars(a), indent=2), encoding="utf8")
    net = Watermark().to(a.device)
    opt = torch.optim.Adam([*net.encoder.parameters(), *net.decoder.parameters()], lr=1e-4)
    adv_opt = torch.optim.Adam(net.adversary.parameters(), lr=1e-4)
    print(a.device, torch.__version__, sum(t.numel() for t in net.parameters()), "parameters", flush=True)
    start = time.monotonic()
    for step in range(1, a.steps+1):
        if paths:
            batch = []
            for _ in range(a.batch):
                if not pool:
                    pool = random.sample(paths, len(paths))
                batch.append(segment(read(pool.pop()), a.samples, True))
            x = torch.cat(batch).to(a.device)
        else:
            x = synth(a.batch, a.samples, a.device)
        msg = message(a.batch, a.device)
        joint = step > a.warmup
        noise = random.choice(["reverb","gaussian","bandpass"]) if joint else "clean"
        losses = update(net, x, msg, opt, adv_opt, noise, joint, a.recompute)
        if step == 1 or step % 25 == 0 or step == a.steps:
            with torch.no_grad():
                y = net.embed(x, msg)
                result = metrics(x, y, msg, net.extract(y))
            row = dict(step=step, noise=noise, **losses, **result,
                       seconds=round(time.monotonic()-start, 2))
            if a.device.startswith("cuda"):
                row["peak_allocated_MiB"] = round(torch.cuda.max_memory_allocated()/2**20)
            with (out/"train.jsonl").open("a", encoding="utf8") as log:
                print(json.dumps(row), file=log)
            print(json.dumps(row), flush=True)
        if step % a.interval == 0 or step == a.steps:
            if validation:
                scores = validate(net, validation, a.samples, a.device, a.seed+1)
                record = dict(step=step, **scores)
                with (out/"validation.jsonl").open("a", encoding="utf8") as f:
                    print(json.dumps(record), file=f)
                print("validation", record, flush=True)
                if scores["acc_pct"] > best:
                    best = scores["acc_pct"]
                    torch.save(dict(config=vars(a), step=step, net=net.state_dict()), out/"best.tmp")
                    (out/"best.tmp").replace(out/"best.pt")
            torch.save(dict(config=vars(a), step=step, net=net.state_dict()), out/"temp.pt")
            (out/"temp.pt").replace(out/"model.pt")


if __name__ == "__main__":
    main()
