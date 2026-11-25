"""Speaker embeddings of original and anonymized speech, seen by a pretrained speaker model (figure 3-4).

The embedding model is SpeechBrain's ECAPA-TDNN trained on VoxCeleb (the one the web demo uses for its
similarity readout). It has never seen anonymized speech, so the figure shows how the voice changes,
not what the challenge's attacker (an ASV retrained on anonymized data) can recover.

    python scripts/speaker_tsne.py --config webapp/config.yaml --libri <LibriSpeech>/test-clean \
        --out ../results/fig3-4_speaker_tsne.png --json ../results/fig3-4_speaker_tsne.json --cache tsne_emb.npz

About 35 minutes on a laptop CPU; with --cache a second run only redraws. Ten test-clean speakers (five female, five male) that are not in the demo target pool, twelve utterances
of 3-15 s each. Row 1 uses the demo pool (six LibriSpeech speakers), not the VoxCeleb pool of table 1.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from a082.service import AnonService

SPEAKERS = {"237": "F", "1221": "F", "1284": "F", "1580": "F", "2094": "F",
            "61": "M", "260": "M", "672": "M", "908": "M", "1320": "M"}
PER_SPEAKER = 12
PANELS = [("orig", "原始语音"), ("knn1", "ID 1 kNN-VC（演示目标池）"), ("tts", "ID 4 级联"),
          ("wc5", "ID 5 WavLM 转换"), ("wc6", "ID 6 + 说话人对抗"), ("wc8", "ID 8 + 两者")]


def utterances(root: Path) -> list[tuple[str, Path]]:
    out = []
    for spk in SPEAKERS:
        files = sorted((root / spk).rglob("*.flac"))
        picked = [f for f in files if 3.0 <= sf.info(f).duration <= 15.0][:PER_SPEAKER]
        out += [(spk, f) for f in picked]
    return out


def nn_accuracy(emb: np.ndarray, labels: list[str]) -> float:
    """Leave-one-out 1-nearest-neighbour speaker accuracy under cosine similarity."""
    e = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    sim = e @ e.T
    np.fill_diagonal(sim, -np.inf)
    lab = np.array(labels)
    return float((lab[sim.argmax(1)] == lab).mean())


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--config", required=True)
    a.add_argument("--libri", required=True, help="LibriSpeech test-clean directory")
    a.add_argument("--out", required=True)
    a.add_argument("--json", required=True)
    a.add_argument("--cache", help="npz with the embeddings: written after computing, reused when it exists")
    args = a.parse_args()

    utts = utterances(Path(args.libri))
    labels = [s for s, _ in utts]
    if args.cache and Path(args.cache).exists():
        emb = dict(np.load(args.cache))
    else:
        emb = embed(args.config, utts)
        if args.cache:
            np.savez(args.cache, **emb)
    plot(emb, utts, labels, args.out, args.json)


def embed(config: str, utts: list[tuple[str, Path]]) -> dict[str, np.ndarray]:
    svc = AnonService.from_yaml(config)
    svc.speaker_similarity(torch.zeros(16000), torch.zeros(16000))  # load the speaker model
    emb = {}
    for key, _ in PANELS:
        rows = []
        for i, (spk, f) in enumerate(utts):
            wav, sr = sf.read(f, dtype="float32")
            x = torch.from_numpy(wav)
            if key != "orig":
                x = svc.anonymize(x, sr, key, seed=f.stem).wav.reshape(-1)
            with torch.inference_mode():
                rows.append(svc._spk.encode_batch(x.reshape(1, -1), normalize=True).reshape(-1).cpu().numpy())
            print(f"{key} {i + 1}/{len(utts)}", flush=True)
        emb[key] = np.stack(rows)
    return emb


def plot(emb: dict, utts: list, labels: list[str], out: str, json_path: str):
    from sklearn.manifold import TSNE
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    stats = {}
    fig, axes = plt.subplots(2, 3, figsize=(13, 9.0))
    colors = plt.get_cmap("tab10")
    for ax, (key, title) in zip(axes.flat, PANELS):
        xy = TSNE(n_components=2, perplexity=20, init="pca", random_state=0).fit_transform(emb[key])
        acc = nn_accuracy(emb[key], labels)
        stats[key] = {"nn_speaker_accuracy": round(acc, 3)}
        for j, spk in enumerate(SPEAKERS):
            m = np.array(labels) == spk
            ax.scatter(xy[m, 0], xy[m, 1], s=22, color=colors(j), marker="o" if SPEAKERS[spk] == "F" else "^",
                       label=f"{spk}（{'女' if SPEAKERS[spk] == 'F' else '男'}）")
        ax.set_title(f"{title}\n最近邻按源说话人归类正确率 {acc:.0%}", fontsize=11)
        ax.set_xticks([]); ax.set_yticks([])
    handles, names = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=10, fontsize=9, title="源说话人（圆点女、三角男）",
               title_fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    Path(json_path).write_text(json.dumps({"speakers": SPEAKERS, "per_speaker": PER_SPEAKER,
                                           "utterances": [f.stem for _, f in utts], "panels": stats},
                                          ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
