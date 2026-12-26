"""Portable multi-panel vector SVG plots for appendix figures."""
from html import escape
import math

import numpy as np


def plots(path, title, items, cols=2):
    width = 520 * cols
    height = 85 + math.ceil(len(items) / cols) * 330
    s = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" font-family="Arial, sans-serif" fill="#16324a">'
        '<rect width="100%" height="100%" fill="white"/>'
    ]

    def label(x, y, t, size=13, anchor="middle"):
        s.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}">{escape(str(t))}</text>')

    def line(x, y, u, v, col="#dce5ea", weight=1):
        s.append(f'<path d="M{x} {y}L{u} {v}" stroke="{col}" stroke-width="{weight}"/>')

    label(25, 32, title, 21, "start")
    for i, (heading, xlabel, series, scale) in enumerate(items):
        l, t = 68 + i % cols * 520, 126 + i // cols * 330
        label(l, t - 57, heading, 16, "start")
        points = [(x, y) for _, p in series for x, y in p if x is not None]
        ticks = sorted({x for x, _ in points})
        lv = [y for _, y in points if y is not None]
        if not ticks or not lv:
            label(l + 195, t + 95, "No valid observations")
            continue
        low, hi = (0, 1) if scale != "quality" else (min(1.0, min(lv)), max(4.7, max(lv)))

        def axis(x):
            if scale == "reverse":
                return -x
            if scale == "log":
                return math.log10(x)
            return x

        start, end = min(map(axis, ticks)), max(map(axis, ticks))
        px = lambda x: l + 406 * (axis(x) - start) / max(1e-8, end - start)
        py = lambda y: t + 192 * (hi - y) / (hi - low)
        for v in np.linspace(low, hi, 6):
            line(l, py(v), l + 406, py(v))
            label(l - 10, py(v) + 4, f"{v:.2f}" if scale == "quality" else f"{100 * v:.0f}%", 12, "end")
        last = -100
        for a in sorted(ticks, key=axis):
            u = px(a)
            line(u, t + 192, u, t + 197, "#829bac")
            if u - last >= 43:
                label(u, t + 212, f"{a:.3g}" if scale != "reverse" else f"{a:.2f}", 12)
                last = u
        label(l + 203, t + 238, xlabel, 14)
        for j, (name, p) in enumerate(series):
            col = ["#0b7397", "#ca5125", "#517836"][j]
            u = l + j * 185
            line(u, t - 26, u + 19, t - 26, col, 3)
            label(u + 25, t - 21, name, 13, "start")
            previous = None
            for x, y in p:
                if x is None or y is None:
                    previous = None
                    continue
                u, v = px(x), py(y)
                if previous:
                    line(*previous, u, v, col, 2.2)
                s.append(f'<circle cx="{u}" cy="{v}" r="3.3" fill="{col}"/>')
                previous = (u, v)
    path.write_text("".join(s) + "</svg>", encoding="utf-8")
