"""Closed four-symbol experiment. Only internally generated integer arrays are used."""

import argparse
import csv
from itertools import product
import json
from pathlib import Path

import numpy as np

from perturbation_message import decode_message, encode_message


SEED = 20261215
SYMBOLS = "ABCD"
CENTERS = np.array([-24, -8, 8, 24])
MODES = ("attenuation", "direct", "cumulative", "cumulative_bounded")
POLICIES = ("first", "random", "minimum_loss")
# Exactly four two-sample blocks per toy symbol. No audio or model input.
STATES = np.array(list(product((-1, 0, 1), repeat=4)), dtype=np.int16)
UNITS = np.repeat(STATES, 2, axis=1)


def collapse(path):
    return tuple(int(label) for i, label in enumerate(path)
                 if label != 4 and (i == 0 or label != path[i - 1]))


PATHS = np.array(list(product(range(5), repeat=4)))
VALID = [np.array([path for path in PATHS if collapse(path) == (label,)]) for label in range(4)]


def probabilities(arrays):
    # The mean of each pair is one scalar observation. Class 4 denotes blank.
    frames = arrays.reshape(-1, 4, 2).mean(axis=2)
    logits = -0.5 * ((frames[:, :, None] - CENTERS) / 6) ** 2
    blank = np.full((*frames.shape, 1), -2.0)
    weights = np.exp(np.concatenate((logits, blank), axis=2))
    return weights / weights.sum(axis=2, keepdims=True)


def losses(prob):
    sums = [prob[:, np.arange(4), paths].prod(axis=2).sum(axis=1) for paths in VALID]
    return -np.log(np.column_stack(sums))


def checks():
    assert collapse([0, 0, 4, 0]) == (0, 0) and collapse([4, 1, 1, 4]) == (1,)
    assert all(len(paths) == 10 for paths in VALID)
    flat = np.full((1, 4, 5), 0.2)
    np.testing.assert_allclose(np.exp(-losses(flat)), 10 / 625)
    # Independent three-state forward computation: leading blank, label, trailing blank.
    probe = probabilities(UNITS * 8)
    for label in range(4):
        before, inside, after = 1.0, 0.0, 0.0
        for frame in probe.transpose(1, 0, 2):
            before, inside, after = (before * frame[:, 4], (before + inside) * frame[:, label],
                                     (inside + after) * frame[:, 4])
        np.testing.assert_allclose(inside + after, np.exp(-losses(probe)[:, label]), rtol=1e-12, atol=0)
    return {"enumerated_paths": len(PATHS), "forward_crosschecks": len(probe) * 4}


def fixtures():
    generator = np.random.default_rng(SEED)
    for index in range(48):
        labels = (index % 4, (index // 4) % 4)
        samples = CENTERS[list(labels), None] + generator.integers(-3, 4, size=(2, 8))
        options = [generator.permutation([k for k in range(4) if k != label]) for label in labels]
        random_indices = generator.integers(0, 3, size=2)
        yield index, labels, samples, options, random_indices


def toy_states(values, mode):
    if mode == "attenuation":
        return values[None, :], np.zeros((1, 8), dtype=np.int16)
    if mode == "direct":
        return values + 8 * UNITS, UNITS
    cumulative = UNITS.cumsum(axis=1)
    if mode == "cumulative_bounded":
        # Match the direct condition's maximum per-slot RMS of eight.
        eligible = (cumulative ** 2).sum(axis=1) <= 8
        return values + 8 * cumulative[eligible], UNITS[eligible]
    return values + 8 * cumulative, UNITS


def run():
    diagnostics = checks()
    records, rankings = [], []
    for index, labels, samples, options, random_indices in fixtures():
        quotient, residues = np.divmod(samples, 2)
        clean = probabilities(samples)
        assert [collapse(row) for row in clean.argmax(axis=2)] == [(v,) for v in labels]
        costs = losses(clean)
        targets = {}
        for slot, candidates in enumerate(options):
            scores = costs[slot, candidates]
            chosen = int(scores.argmin())
            rankings.append({"case": index, "slot": slot, "source": SYMBOLS[labels[slot]],
                             "order": "".join(SYMBOLS[k] for k in candidates),
                             "loss_1": scores[0], "loss_2": scores[1], "loss_3": scores[2],
                             "selected_index": chosen, "random_index": int(random_indices[slot])})
            targets[slot] = (candidates[0], candidates[random_indices[slot]], candidates[chosen])
        for mode in MODES:
            tables = []
            for values in quotient:
                states, units = toy_states(values, mode)
                prob = probabilities(states)
                tables.append((states, units, losses(prob), prob.argmax(axis=2)))
            for policy_index, policy in enumerate(POLICIES):
                hits = 0
                decoded, requested = [], []
                initial_cost = final_cost = squared_error = 0.0
                packet_bytes = 0
                for slot, (states, units, scores, paths) in enumerate(tables):
                    target = targets[slot][policy_index]
                    best = int(scores[:, target].argmin())
                    initial_cost += float(costs[slot, target])
                    final_cost += float(scores[best, target])
                    squared_error += float(np.sum((states[best] - quotient[slot]) ** 2))
                    result = collapse(paths[best])
                    hits += int(result == (target,))
                    decoded.append("".join(SYMBOLS[k] for k in result) or "_")
                    requested.append(SYMBOLS[target])
                    packet = encode_message(units[best], slot * 8, 8, 2)
                    recovered, offset, scale, decay = decode_message(packet)
                    assert offset == slot * 8 and np.array_equal(recovered, units[best])
                    delta = recovered.cumsum() if mode.startswith("cumulative") else recovered
                    restored = (states[best] - int(scale) * delta.astype(int)) * int(decay) + residues[slot]
                    np.testing.assert_array_equal(restored, samples[slot])
                    packet_bytes += len(packet)
                if mode in ("direct", "cumulative_bounded"):
                    assert squared_error <= 16 * 8 ** 2
                records.append({"case": index, "policy": policy, "mode": mode,
                                "source": "".join(SYMBOLS[k] for k in labels), "requested": "".join(requested),
                                "decoded_slots": "|".join(decoded), "slot_hits": hits, "both_hit": hits == 2,
                                "clean_target_loss": initial_cost, "final_target_loss": final_cost,
                                "rms_vs_attenuated": (squared_error / 16) ** 0.5,
                                "coefficient_packet_bytes": packet_bytes, "extra_residue_bits": 16,
                                "integer_roundtrip": True})
    counts = {mode: len(toy_states(np.zeros(8), mode)[0]) for mode in MODES}
    diagnostics.update({"seed": SEED, "cases": 48, "slots_per_case": 2, "states_per_slot": counts,
                        "scope": "four abstract symbols; independent four-frame slots; exhaustive discrete search",
                        "groups": {}})
    for policy, mode in product(POLICIES, MODES):
        rows = [row for row in records if row["policy"] == policy and row["mode"] == mode]
        assert len(rows) == 48
        diagnostics["groups"][policy + "/" + mode] = {
            "both_hit": sum(row["both_hit"] for row in rows),
            "slot_hits": sum(row["slot_hits"] for row in rows),
            "mean_clean_loss": float(np.mean([row["clean_target_loss"] for row in rows])),
            "mean_final_loss": float(np.mean([row["final_target_loss"] for row in rows])),
            "mean_rms": float(np.mean([row["rms_vs_attenuated"] for row in rows])),
            "exact": sum(row["integer_roundtrip"] for row in rows)}
    return diagnostics, rankings, records


def save(output):
    summary, rankings, records = run()
    output.mkdir(parents=True, exist_ok=False)
    for name, rows in (("rankings", rankings), ("cases", records)):
        with (output / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    save(parser.parse_args().output)
