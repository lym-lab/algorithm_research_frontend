"""Build manuscript tables from independent evaluation records."""

import argparse
import csv
import html
import json
import sqlite3
import tempfile
from pathlib import Path


METHODS = {
    "WavMark": "wavmark_core", "AudioSeal": "audioseal_core", "TimbreWM": "timbre",
    "VoiceMark": "voicemark", "WMCodec": "wmcodec", "Ours": "ours_core",
}
VARIANTS = {
    "Full Model": "ours_core", "w/o Spectrogram Fusion": "no_fusion",
    "w/o VAD Loss": "no_vad", "w/o Feature Pyramid": "no_pyramid",
}
QUALITY_METHODS = ("WavMark", "TimbreWM", "AudioSeal", "VoiceMark", "WMCodec", "Ours")
UNSEEN = {"ClearerVoice", "FACodec", "SpeechTokenizer", "HiFiGAN"}


def read_database(path):
    if not path.is_file():
        return {}, {}
    with sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True) as db:
        robust = {
            name: (count, acc, far) for name, count, acc, far in db.execute("""
            SELECT distortion, COUNT(*), SUM(bits_correct) * 1.0 / SUM(nbits), AVG(far_error)
            FROM predictions
            GROUP BY distortion
            """)
        }
        quality = db.execute("SELECT COUNT(*), AVG(pesq), AVG(stoi), AVG(si_snr) FROM quality").fetchone()
    return robust, dict(zip(("count", "PESQ", "STOI", "SI-SNR"), quality, strict=True))


def write_csv(path, headers, rows):
    with tempfile.NamedTemporaryFile(
        mode="w", newline="", encoding="utf-8", dir=path.parent, prefix=path.name + ".", delete=False,
    ) as handle:
        temporary = Path(handle.name)
        try:
            writer = csv.writer(handle)
            writer.writerow(headers)
            writer.writerows(rows)
            handle.close()
            temporary.replace(path)
        finally:
            handle.close()
            temporary.unlink(missing_ok=True)


def averages(data, names, count):
    rows = [data.get(name) for name in names]
    if any(row is None or row[0] != count for row in rows):
        return (None, None)
    return tuple(sum(row[column] for row in rows) / len(rows) for column in (1, 2))


def pair_for(data, name, count):
    row = data.get(name)
    return row[1:] if row and row[0] == count else (None, None)


def read_mos(path, count, column):
    if not path.is_file():
        return None
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != count or column not in (rows[0] if rows else {}):
        return None
    scores = [float(row[column]) for row in rows]
    return sum(scores) / len(scores)


def format_row(label, values):
    return [label, *("" if value is None else f"{value:.2f}" for value in values)]


def write_manuscript_tables(directory):
    titles = {
        "I": "Robustness on speech reconstruction",
        "II": "Robustness against traditional audio distortions",
        "III": "Objective audio quality",
        "IV": "Ablation study",
    }
    layout = [
        "<!doctype html><html lang='en'><meta charset='utf-8'>",
        "<title>AlignMark reproduction tables</title>",
        "<style>"
        "body{font:15px/1.45 system-ui,sans-serif;margin:2.2rem;color:#1c2835}"
        "h1{font-size:1.65rem}h2{font-size:1.12rem;margin:0 0 .65rem}"
        "section{margin:2rem 0;overflow-x:auto}"
        "table{border-collapse:collapse;width:max-content;font-variant-numeric:tabular-nums}"
        "th,td{padding:.32rem .7rem;text-align:right;border-bottom:1px solid #d6dde3}"
        "thead th{background:#edf3f7}thead th[colspan]{text-align:center}"
        "th:first-child,td:first-child{text-align:left}td.empty{color:#677485}"
        "tbody tr:last-child{border-bottom:2px solid #536575}"
        "</style>",
        "<main><h1>AlignMark reproduction results</h1>",
        "<p>Each reported condition includes all 600 evaluation clips. "
        "A dash marks a condition awaiting full results.</p>",
    ]
    for number, title in titles.items():
        with (directory / f"Table_{number}.csv").open(encoding="utf8", newline="") as handle:
            header, *data = list(csv.reader(handle))
        if number in {"I", "II"}:
            grouped = "".join(f"<th scope='colgroup' colspan='2'>{html.escape(name)}</th>" for name in METHODS)
            subheaders = "<th scope='col'>ACC ↑</th><th scope='col'>FAR ↓</th>" * len(METHODS)
            headings = f"<tr><th scope='col' rowspan='2'>Method</th>{grouped}</tr><tr>{subheaders}</tr>"
        else:
            cells = [f"<th scope='col'>{html.escape(header[0])}</th>"]
            cells.extend(f"<th scope='col'>{html.escape(metric)} {'↓' if metric == 'FAR' else '↑'}</th>"
                         for metric in header[1:])
            headings = f"<tr>{''.join(cells)}</tr>"
        layout.append(f"<section><h2>Table {number}. {title}</h2><table><thead>{headings}</thead><tbody>")
        for label, *values in data:
            cells = [f"<td>{html.escape(value)}</td>" if value else "<td class='empty'>—</td>" for value in values]
            if number in {"I", "II"} and label == "Average" and all(values):
                best = (max(map(float, values[::2])), min(map(float, values[1::2])))
                for i, value in enumerate(values):
                    if float(value) == best[i % 2]:
                        cells[i] = f"<td><strong>{value}</strong></td>"
            mark = "<sup>†</sup>" if number == "I" and label in UNSEEN else ""
            layout.append(f"<tr><th scope='row'>{html.escape(label)}{mark}</th>{''.join(cells)}</tr>")
        layout.append("</tbody></table>")
        if number == "I":
            layout.append("<p>† Reconstruction model unseen as a training distortion.</p>")
        layout.append("</section>")
    layout.append("</main></html>")
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf8", dir=directory, prefix="tables.", delete=False,
    ) as handle:
        path = Path(handle.name)
        try:
            handle.write("\n".join(layout))
            handle.close()
            path.replace(directory / "Tables_I-IV.html")
        finally:
            handle.close()
            path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--protocol", type=Path, default=Path(__file__).with_name("protocol.json"))
    parser.add_argument("--expected", default=600, type=int)
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    count = args.expected
    data = {name: read_database(args.input / f"{stem}.sqlite") for name, stem in METHODS.items()}
    for section, suffix in [("reconstruction", "I"), ("traditional", "II")]:
        names = list(protocol[section])
        columns = [f"{name} {metric}" for name in METHODS for metric in ("ACC", "FAR")]
        mean = [item for robust, _ in data.values() for item in averages(robust, names, count)]
        body = []
        for condition in names:
            values = [item for robust, _ in data.values() for item in pair_for(robust, condition, count)]
            body.append(format_row(condition, values))
        body.append(format_row("Average", mean))
        write_csv(args.output / f"Table_{suffix}.csv", ["Distortion", *columns], body)

    body = []
    progress = []
    for method in QUALITY_METHODS:
        key = METHODS[method]
        robust, quality = data[method]
        nisqa = read_mos(args.input / "mos" / key / "NISQA_results.csv", count, "mos_pred")
        quality_cells = [quality[label] if quality.get("count") == count else None for label in ("PESQ", "STOI", "SI-SNR")]
        body.append(format_row(method, [nisqa, *quality_cells]))
        for condition in ("Identity", *protocol["reconstruction"], *protocol["traditional"]):
            progress.append([method, condition, robust.get(condition, (0,))[0], count])
    write_csv(args.output / "Table_III.csv", ["Method", "NISQA", "PESQ", "STOI", "SI-SNR"], body)
    write_csv(args.output / "coverage.csv", ["Method", "Distortion", "Scored", "Expected"], progress)
    abi = []
    for name, key in VARIANTS.items():
        robust, quality = read_database(args.input / f"{key}.sqlite")
        acc, far = averages(robust, [*protocol["reconstruction"], *protocol["traditional"]], count)
        pesq = quality.get("PESQ") if quality.get("count") == count else None
        stoi = quality.get("STOI") if quality.get("count") == count else None
        abi.append(format_row(name, [acc, far, pesq, stoi]))
    ablation_header = ["Method", "ACC", "FAR", "PESQ", "STOI"]
    write_csv(args.output / "Table_IV.csv", ablation_header, abi)
    retrained = args.input / "retrained_full.sqlite"
    if retrained.is_file():
        robust, quality = read_database(retrained)
        acc, far = averages(robust, [*protocol["reconstruction"], *protocol["traditional"]], count)
        if acc is not None and quality.get("count") == count:
            control = format_row("Full Model (retrained)", [acc, far, quality["PESQ"], quality["STOI"]])
            write_csv(args.output / "Table_IV_retrained_control.csv", ablation_header, [control, *abi[1:]])
    scores = [
        format_row(method, [read_mos(args.input / "mos" / METHODS[method] / "visqol.csv", count, "visqol")])
        for method in QUALITY_METHODS
    ]
    write_csv(args.output / "Figure_4_scores.csv", ["Method", "ViSQOL MOS"], scores)
    write_manuscript_tables(args.output)
    print(f"Saved tables and coverage to {args.output}")


if __name__ == "__main__":
    main()
