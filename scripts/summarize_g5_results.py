"""Rebuild report tables and figures from the G5 historical logs, without attacks."""

import csv
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.service.waveform import save_waveform_compare_png


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def number(value):
    return "N/A" if value is None else value


def main():
    output = ROOT / "results_group_42"
    logs = json.loads((output / "experiment_logs.json").read_text(encoding="utf-8"))
    with (output / "experiment_results.csv").open(encoding="utf-8-sig", newline="") as stream:
        original_rows = list(csv.DictReader(stream))
    assert len(logs) == len(original_rows) == 156

    # Infer the source block count from the duration and verified G5 rate;
    # cross-check it against the complete no-attack run for each input.
    controls = {r["input_sha256"]: r for r in logs
                if r["mode"] == "fixed" and r["attack_metadata"]["attack_name"] == "none"}
    rows = []
    groups = defaultdict(list)
    for original, log in zip(original_rows, logs, strict=True):
        attack = log["attack_metadata"]
        stats = log["metrics"]
        assert (original["audio_file"], original["mode"]) == (log["input_file"], log["mode"])
        assert original["attack"].split("(")[0] == attack["attack_name"]
        assert attack["sample_rate"] == 44100
        expected = log["orig_sample_count"] // 4410 // 64
        control = controls[log["input_sha256"]]["metrics"]
        assert control["total_blocks"] == control["valid_blocks"] == expected == 2
        assert control["frames_tested"] == expected * 64
        count = stats["total_blocks"]
        compared = stats["details"].get("compared_bits_across_synced_blocks")
        errors = stats["details"].get("wrong_bits_across_synced_blocks")
        if stats["valid_blocks"] == 0:
            compared = errors = 0
        assert compared == stats["valid_blocks"] * 32 and 0 <= errors <= compared
        coverage = compared / (expected * 32) if count <= expected or compared == 0 else None
        row = {
            **original, "embed_rate_bps": 10, "boundary_smoothing": "off",
            "expected_blocks": expected, "detected_blocks": count,
            "valid_blocks": stats["valid_blocks"], "wrong_bits": errors, "compared_bits": compared,
            "coverage": number(coverage),
            "coverage_basis": ("ordinal_proxy_no_block_identity" if coverage is not None
                               else "extra_blocks_without_per_block_results"),
            "ber_synced": number(errors / compared if compared else None),
        }
        rows.append(row)
        groups[row["attack"], row["mode"]].append(row)
    write_csv(output / "experiment_results_g4.csv", rows)

    summaries = []
    for (attack, mode), items in groups.items():
        available = [r["coverage"] for r in items if r["coverage"] != "N/A"]
        bits = sum(r["compared_bits"] for r in items)
        errors = sum(r["wrong_bits"] for r in items)
        summaries.append(dict(
            attack=attack, mode=mode, samples=len(items),
            sync_rate_mean=round(mean(float(r["sync_rate"]) for r in items), 6),
            coverage_mean=round(mean(available), 6) if available else "N/A",
            coverage_samples=len(available),
            expected_blocks=sum(r["expected_blocks"] for r in items),
            detected_blocks=sum(r["detected_blocks"] for r in items),
            valid_blocks=sum(r["valid_blocks"] for r in items),
            wrong_bits=errors, compared_bits=bits, ber_synced=number(errors / bits if bits else None),
            correct_ids=sum(r["exact_match"] == "True" for r in items),
            embedding_snr_db_mean=round(mean(float(r["snr_db"]) for r in items), 3),
        ))
    write_csv(output / "summary_table_g4.csv", summaries)
    plot_metrics(output, summaries)

    samples = ROOT / "public" / "samples" / "group_42_audio_watermark"
    host, rate = sf.read(samples / "input.wav")
    marked, marked_rate = sf.read(samples / "marked.wav")
    assert host.shape == marked.shape and rate == marked_rate
    save_waveform_compare_png(host, marked, rate, output / "waveform_compare.png", dpi=200)


def plot_metrics(output, summaries):
    labels = list(dict.fromkeys(item["attack"] for item in summaries))
    indexed = {(r["attack"], r["mode"]): r for r in summaries}
    fig, (sync, ber) = plt.subplots(2, 1, figsize=(11, 6.7), sharex=True, layout="constrained")
    for mode, shift, color, name in (("fixed", -.19, "#64748b", "Fixed framing"),
                                     ("controlled_reframe", .19, "#2563eb", "Controlled reframing")):
        positions = [i + shift for i in range(len(labels))]
        items = [indexed[label, mode] for label in labels]
        sync.bar(positions, [100 * r["sync_rate_mean"] for r in items], width=.36, color=color, label=name)
        measured = [(x, 100 * r["ber_synced"]) for x, r in zip(positions, items) if r["ber_synced"] != "N/A"]
        if measured:
            ber.scatter(*zip(*measured), color=color, s=21)
        for x, item in zip(positions, items):
            if item["ber_synced"] == "N/A":
                ber.text(x, .12, "N/A", color=color, rotation=90, ha="center", va="bottom",
                         fontsize=8, transform=ber.get_xaxis_transform())
    sync.set(ylabel="Mean sync success (%)", ylim=(0, 110))
    sync.legend(ncols=2)
    max_ber = max((100 * r["ber_synced"] for r in summaries if r["ber_synced"] != "N/A"), default=0)
    ber.set(ylabel="Payload BER (%)", ylim=(-.12, max(1, max_ber * 1.1)))
    ber.set_xticks(range(len(labels)))
    ber.set_xticklabels(["Clean", "AWGN\n20 dB", "AWGN\n10 dB", "Gain\n0.8",
                        "LPF\n4 kHz", "Jitter\n1%", "Jitter\n5%", "Fourier\n90%", "Fourier\n110%",
                        "Time\n90%", "Time\n110%", "Pitch\n90%", "Pitch\n110%"])
    for ax in (sync, ber):
        ax.grid(axis="y", alpha=.25)
        ax.set_axisbelow(True)
    fig.suptitle("G5 attack results | 6 tracks, 10 bps, smoothing off")
    fig.savefig(output / "attack_sync_ber.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    main()
