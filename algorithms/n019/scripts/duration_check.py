from pathlib import Path as P
import json, hashlib, numpy as np, sys, torch, time
import os

out = P(os.environ["N019_OFFICIAL_RUNS"]) / "duration_check"
(out / "qa").mkdir(parents=True, exist_ok=True)

from n019.audio import (
    collapse_consecutive,
    round_durations_with_residual,
    sanitize_predicted_durations,
)
from n019.duration import DurationModelConfig, UnitDurationPredictor

torch.set_num_threads(2)
base = P(os.environ["N019_OFFICIAL_DATA"]) / "libri_test"
arc = base / "units"


def rec(p):
    return [json.loads(s) for s in p.read_text("utf8").splitlines()]


a = rec(arc / "unit_records.jsonl")
mapping = {x["source_id"]: x["target_speaker"] for x in rec(base / "targets.jsonl")}
assert len(a) == len(mapping) == 1934
ckdir = P(os.environ["N019_DU_ASSETS"])
model = []
for n in ["pred_duration.pt", "nt_duration.pt", "ecapa_duration.pt"]:
    d = torch.load(ckdir / n, map_location="cpu", weights_only=True)
    m = UnitDurationPredictor(DurationModelConfig(**d["model_config"]))
    m.load_state_dict(d["model"])
    m.eval()
    model.append(m)
    print(n, d.get("epoch"), d["model_config"], list(d)[:15], flush=True)
b = []
for path in [ckdir / "nt_target_bank.npz", ckdir / "ecapa_target_bank.npz"]:
    with np.load(path) as f:
        b.append({k: torch.from_numpy(f[k]).reshape(-1).float() for k in f.files})
assert set(b[0]) == set(b[1])
rng = np.random.default_rng(20261224)


def rd(y):
    return round_durations_with_residual(
        sanitize_predicted_durations(y)[0], minimum_one=True
    ).numpy()


codes = []
target_ids = []
layers = []
neg = [0] * 3
start = time.time()
with torch.inference_mode():
    for j, z in enumerate(a):
        c = torch.from_numpy(np.load(P(z["codes_path"])).astype("int64"))
        u, d = collapse_consecutive(c)
        assert (
            len(c) == z["num_frames"]
            and len(u) == z["num_frames_collapsed"]
            and int(c.min()) >= 0
            and int(c.max()) < 200
        )
        ids = [mapping[z["id"]]] + list(rng.choice(sorted(b[0]), 8, replace=False))
        target_ids.append(ids)
        codes.append(u.numpy())
        pred = model[0](u[None])[0]
        neg[0] += int((pred < 0).sum())
        mat = [d.numpy(), rd(pred)]
        for q, bank in enumerate(b):
            vec = torch.stack([bank[k] for k in ids])
            yy = model[q + 1](u[None].expand(len(ids), -1), vec)
            neg[q + 1] += int((yy[0] < 0).sum())
            mat.extend([rd(v) for v in yy])
        layers.append(np.stack(mat))
        if j % 200 == 0:
            print(j, round(time.time() - start, 1), flush=True)
np.savez_compressed(
    out / "qa/duration.npz",
    mat=np.concatenate(layers, 1).astype("int16"),
    units=np.concatenate(codes),
    size=[len(c) for c in codes],
    targets=target_ids,
    neg=neg,
)
print("done", neg)
