"""Post-run training audit and comparison CSV summary."""
import csv
import json

from .schedule import monitor_at


def audit(root, arms, status):
    targets = {a: 73000 for a in arms}
    shared = set()
    fingerprints = {}
    status["audit"] = {}
    for arm in arms:
        path = root / arm
        cfg = json.loads((path / "config.json").read_text(encoding="utf-8"))
        meta = json.loads((path / "runtime.json").read_text(encoding="utf-8"))
        shared.add((meta["shared_init"], meta["disc_init"]))
        end = targets[arm]
        if json.loads((path / "complete.json").read_text(encoding="utf-8"))["step"] != end:
            raise RuntimeError("Incomplete " + arm)
        if (
            cfg["use_tf"] != (arm != "no_tf")
            or cfg["tf_params"]["adaptive_gamma"] != (arm != "no_gamma")
            or cfg["model"]["message_head"] != ("linear" if arm == "no_crossattn" else "cross_attention")
            or cfg["model"]["message_conditioning"] != ("mean_repeat" if arm == "no_temporal" else "temporal")
        ):
            raise RuntimeError("Unexpected ablation " + arm)
        expected = {i for i in range(1, end + 1) if monitor_at(i)}
        for name in ("monitor_metrics", "val_metrics"):
            if expected:
                with (path / (name + ".jsonl")).open(encoding="utf-8") as f:
                    if {json.loads(l)["step"] for l in f} != expected:
                        raise RuntimeError("Missing validation " + arm)
        count = 0
        with (path / "metrics.jsonl").open(encoding="utf-8") as f:
            for i, line in enumerate(f):
                r = json.loads(line)
                if r["step"] != i or r["balance"] != (i >= cfg["quality_balance_step"]):
                    raise RuntimeError(f"Incorrect stage or step {arm} {i}")
                if ("applied_weight_tf" in r) != cfg["use_tf"]:
                    raise RuntimeError("Unexpected TF gradient " + arm)
                if r["applied_q_scale"] != 1 or r["q_budget"] is not None:
                    raise RuntimeError("Unexpected quality scaling")
                for k in ("l1", "msspec", "feat", "adv", "tf"):
                    if k == "tf" and not cfg["use_tf"]:
                        continue
                    factor = r["applied_weight_" + k]
                    if not factor > 0 or (not r["balance"] and factor != cfg["lambda_" + k]):
                        raise RuntimeError(f"Invalid {k} weight {arm} {i}")
                if i < 16 or i % 100 == 0:
                    pair = (r["batch_hash"], r["message_hash"])
                    if fingerprints.setdefault(i, pair) != pair:
                        raise RuntimeError(f"Data/message mismatch {arm} {i}")
                count += 1
        if count != end:
            raise RuntimeError("Incomplete training log " + arm)
        status["audit"][arm] = dict(steps=count, validation=len(expected), shared_init=meta["shared_init"])
    if len(shared) != 1:
        raise RuntimeError("Different initial shared parameters")


def summarize(root, arms, dst):
    targets = {a: 73000 for a in arms}
    with (dst / "comparison.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "arm",
                "step",
                "monitor_bit",
                "monitor_det",
                "monitor_attr",
                "fixed_rms",
                "fixed_snr_db",
                "fixed_high7900",
                "fixed_active_bits",
                "fixed_saturation",
                "fixed_si_snr_db",
                "low20",
                "near4000",
                "joint_correct",
                "identity_bit",
                "fixed_peak_hz",
                "fixed_overload",
            ]
        )
        for arm in arms:
            def load(name):
                p = root / arm / name
                data = {}
                if p.exists():
                    for line in p.read_text(encoding="utf-8").splitlines():
                        try:
                            v = json.loads(line)
                            data[v["step"]] = v
                        except json.JSONDecodeError:
                            continue
                return data

            fixed = load("fixed.jsonl")
            for step, v in sorted(load("monitor_metrics.jsonl").items()):
                if step > targets[arm]:
                    continue
                a = list(v["accs"].values())
                bit, det, att = [sum(t[k] for t in a) / len(a) for k in ["bit_acc", "det_acc", "attr_acc"]]
                s = fixed.get(step, {})
                w.writerow(
                    [
                        arm,
                        step,
                        bit,
                        det,
                        att,
                        *[s.get(k) for k in ("rms", "snr_db", "high7900", "active_bits", "saturated")],
                        s.get("si_snr_db"),
                        s.get("low20"),
                        s.get("near4000"),
                        sum(t["tpr"] * t["attr_acc"] for t in a) / len(a),
                        v["accs"].get("identity", {}).get("bit_acc"),
                        s.get("peak_hz"),
                        s.get("overload"),
                    ]
                )
                print(arm, step, "monitor_bit", round(bit, 4), "fixed_rms", s.get("rms"), flush=True)
