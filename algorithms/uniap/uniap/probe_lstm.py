"""Section IV: reset x_t, h_(t-1), c_(t-1) for collected letter frames.

The sampling rule is explicit: collapsed greedy nonblank letter transitions,
up to 50 per letter. Authors' exact segment sampling rule is unavailable.
This measures preservation of the model's original predicted character,
not ground-truth ASR accuracy. No parameters are trained.
"""
import argparse
import json
from pathlib import Path
import torch
from .data import load_manifest, read_wave
from .deepspeech import DeepSpeech093
from .protocol import file_hash


def recurrent_step(rnn, x, h, c):
    gates = x @ rnn.weight_ih_l0.T + h @ rnn.weight_hh_l0.T + rnn.bias_ih_l0 + rnn.bias_hh_l0
    i, f, g, o = gates.chunk(4, -1)
    c_new = f.sigmoid() * c + i.sigmoid() * g.tanh()
    return o.sigmoid() * c_new.tanh(), c_new


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "alphabet", "manifest", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--per-letter", type=int, default=50)
    p.add_argument("--max-utterances", type=int, default=3300)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    if min(args.per_letter, args.max_utterances) <= 0:
        p.error("positive sample limits required")
    model = DeepSpeech093(args.model).to(args.device)
    tokens = json.loads(args.alphabet.read_text())
    import random
    rows = load_manifest(args.manifest)
    random.Random(args.seed).shuffle(rows)
    letters = {c: {"count": 0, "baseline": 0, "reset_x": 0, "reset_h": 0, "reset_c": 0} for c in "abcdefghijklmnopqrstuvwxyz"}
    sampled = []
    def classify(h):
        return model.layers["layer_6"](model.layers["layer_5"](h).clamp(0, 20)).argmax(-1)
    with torch.no_grad():
        for row in rows[:args.max_utterances]:
            wave = read_wave(row["audio"], args.device)
            x, lengths = model.frontend(wave[None], torch.tensor([len(wave)], device=args.device))
            for name in ("layer_1", "layer_2", "layer_3"):
                x = model.layers[name](x).clamp(0, 20)
            h = x.new_zeros(model.rnn.hidden_size)
            c = h.clone()
            previous = None
            for frame, current in enumerate(x[0]):
                next_h, next_c = recurrent_step(model.rnn, current, h, c)
                label = int(classify(next_h))
                character = tokens[label]
                if character in letters and label != previous and letters[character]["count"] < args.per_letter:
                    stats = letters[character]
                    stats["count"] += 1
                    stats["baseline"] += 1
                    for name, a, b, d in (("reset_x", torch.zeros_like(current), h, c),
                                           ("reset_h", current, torch.zeros_like(h), c),
                                           ("reset_c", current, h, torch.zeros_like(c))):
                        changed_h, _ = recurrent_step(model.rnn, a, b, d)
                        stats[name] += int(int(classify(changed_h)) == label)
                    sampled.append({"id": row["id"], "frame": frame, "character": character})
                previous, h, c = label, next_h, next_c
            if all(v["count"] >= args.per_letter for v in letters.values()):
                break
    count = sum(v["count"] for v in letters.values())
    report = {"letters": letters, "collected": count, "target": args.per_letter * 26,
              "complete": all(v["count"] == args.per_letter for v in letters.values()),
              "pooled_preservation_rate": {k: sum(v[k] for v in letters.values()) / count if count else None
                                           for k in ("reset_x", "reset_h", "reset_c")},
              "model_sha256": file_hash(args.model), "sampling": "seeded greedy letter transitions", "sampled_frames": sampled}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "sampled_frames"}, indent=2))


if __name__ == "__main__":
    main()
