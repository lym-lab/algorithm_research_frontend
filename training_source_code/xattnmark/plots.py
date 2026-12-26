"""Render SVG tables and plots for Tables 1/4 and Figures 5/6."""
import csv
from html import escape
import json
from pathlib import Path
import statistics
import sys

from .common import ARCH, LABELS, ORDER


def read(root, stem):
    paths = list(root.glob(stem + ".json"))
    if len(paths) != 1:
        raise ValueError(stem)
    return json.loads(paths[0].read_text(encoding="utf-8"))


def csv_file(root, name, rows):
    with (root / (name + ".csv")).open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)


def svg(root, name, w, h):
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
        f'width="{w}" height="{h}" font-family="Arial, sans-serif" fill="#192331">'
        '<rect width="100%" height="100%" fill="white"/>'
    ]

    def txt(x, y, s, size=15, anchor="middle"):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}">{escape(str(s))}</text>')

    def line(x, y, x2, y2, color="#d6dce0"):
        parts.append(f'<path d="M{x} {y}L{x2} {y2}" stroke="{color}"/>')

    def done():
        (root / (name + ".svg")).write_text("".join(parts) + "</svg>", encoding="utf-8")

    return parts, txt, line, done


def table(root, name, headers, rows, width):
    parts, txt, line, done = svg(root, name, width, 42 + 28 * len(rows))
    for i, row in enumerate([headers] + rows):
        y = 24 + 28 * i
        for j, value in enumerate(row):
            txt(
                12 if j == 0 else 195 + (j - 0.5) * (width - 195) / (len(headers) - 1),
                y,
                value,
                14,
                "start" if j == 0 else "middle",
            )
        line(10, y + 8, width - 10, y + 8, "#263848" if i in [0, len(rows)] else "#e3e8ee")
    done()


def figures(root):
    records = [read(root, e) for e in ORDER]
    fields = ["acc", "tpr", "fpr", "att", "N100", "N1000", "N10000"]
    rows = [[e] + [r[k] for k in fields] for e, r in zip(ORDER, records)]
    avg = [
        None if any(r[k] is None for r in records) else statistics.mean(r[k] for r in records)
        for k in fields
    ]
    rows.append(["Average", *avg])
    csv_file(root, "Table1", [["Edit", *fields], *rows])
    table(
        root,
        "Table1",
        ["Edit", "Accuracy", "TPR", "FPR", "Attribution"],
        [[r[0].replace("_", " ")] + [f"{v:.4f}" if v is not None else "N/A" for v in r[1:5]] for r in rows],
        730,
    )
    for table_name, columns in [
        ("Table6", ["acc", "tpr", "fpr", "auc"]),
        ("Table7", ["N100", "N1000", "N10000", "att"]),
    ]:
        data = [[r[key] for key in columns] for r in records]
        means = [None if None in col else statistics.mean(col) for col in zip(*data)]
        csv_file(
            root,
            table_name,
            [["Edit", *columns], *[[e, *row] for e, row in zip(ORDER, data)], ["Average", *means]],
        )
    csv_file(root, "Figure5", [["Users", "Attribution"], *zip([100, 1000, 10000], avg[-3:])])
    parts, txt, line, done = svg(root, "Figure5", 550, 365)
    txt(55, 25, "XAttnMark   /   Attribution accuracy (%)", 16, "start")
    for v in range(0, 101, 20):
        y = 307 - 2.5 * v
        txt(44, y + 5, v, 14, "end")
        line(55, y, 530, y)
    for i, (label, value) in enumerate(zip(["100", "1,000", "10,000"], avg[-3:])):
        x = 135 + 155 * i
        txt(x, 328, label)
        if value is None:
            txt(x, 300, "N/A")
        else:
            h = 250 * value
            parts.append(f'<rect x="{x - 36}" y="{307 - h}" width="72" height="{h}" fill="#dc5055"/>')
            txt(x, 300 - h, f"{value * 100:.2f}")
    txt(290, 353, "Users")
    done()


def curves(root):
    data_curves = [read(root, g + "_curve")["monitor"] for g in ARCH]
    data = [[k, *[100 * c[str(k)] for c in data_curves]] for k in range(1000, 73001, 1000)]
    csv_file(root, "Figure6", [["Steps", *ARCH], *data])
    parts, txt, line, done = svg(root, "Figure6", 730, 425)
    txt(64, 26, "Message bit accuracy (%)", 16, "start")
    x = lambda k: 64 + 640 * k / 73000
    y = lambda v: 360 - (v - 45) * 5.6
    for v in range(50, 101, 10):
        txt(54, y(v) + 5, v, 14, "end")
        line(64, y(v), 704, y(v))
    for k in [0, 10, 20, 30, 40, 50, 60, 73]:
        line(x(1000 * k), 52, x(1000 * k), 360, "#edf0f2")
        txt(x(1000 * k), 382, k)
    txt(384, 410, "Training steps (k)")
    for i, (color, dash) in enumerate(zip(["#cc343e", "#279354", "#245bbb"], ["none", "8 4", "3 3"])):
        pts = " ".join(f"{x(r[0]):.2f},{y(r[i + 1]):.2f}" for r in data)
        parts.append(
            f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2.8" stroke-dasharray="{dash}"/>'
        )
        u = [263, 405, 574][i]
        parts.append(f'<path d="M{u} 22h24" stroke="{color}" stroke-width="3" stroke-dasharray="{dash}"/>')
        txt(u + 30, 27, LABELS[ARCH[i]], 14, "start")
    done()


def quality(root):
    with (root / "Table4.csv").open(encoding="utf-8") as f:
        _, *rows = list(csv.reader(f))
    table(
        root,
        "Table4",
        ["Model", "SI-SNR (dB)", "PESQ", "STOI", "ViSQOL", "L(residual) LUFS"],
        [[LABELS[g]] + [f"{float(v):.{d}f}" for v, d in zip(vals, [2, 2, 3, 2, 2])] for g, *vals in rows],
        805,
    )


if __name__ == "__main__":
    root = Path(sys.argv[1])
    figures(root)
    curves(root)
    if (root / "Table4.csv").exists():
        quality(root)
