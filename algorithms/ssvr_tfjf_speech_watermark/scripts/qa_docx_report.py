"""QA the generated Word report: structure + leaked Markdown syntax.

    python scripts/qa_docx_report.py --docx docs/项目报告_合并版.docx
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph

# Windows consoles default to GBK; the outline below may contain bullet or
# CJK punctuation that cannot be encoded there.
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # pragma: no cover - non-reconfigurable stdout
    pass

LEAK_PATTERNS = [
    ("bold **", re.compile(r"\*\*")),
    ("inline code `", re.compile(r"`")),
    ("md link ](", re.compile(r"\]\(")),
    ("md heading #", re.compile(r"^#{1,6}\s")),
    ("md table |", re.compile(r"^\s*\|")),
    ("md hr ---", re.compile(r"^-{3,}\s*$")),
    ("md image ![", re.compile(r"!\[")),
]
# an asterisk that is neither a path glob (data/*.wav) nor part of a bold run
RE_STAR = re.compile(r"(?<![/\w*])\*(?!\.\w)")


def iter_block_items(doc):
    body = doc.element.body
    for child in body.iterchildren():
        if child.tag.endswith("}p"):
            yield Paragraph(child, doc)
        elif child.tag.endswith("}tbl"):
            yield Table(child, doc)


def is_code_paragraph(para: Paragraph) -> bool:
    """Fenced code blocks are rendered as one Consolas run; they may legally
    contain ``#``, ``|`` and ``*``."""
    runs = para.runs
    return bool(runs) and all(r.font.name == "Consolas" for r in runs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--docx", default="docs/项目报告_合并版.docx")
    args = ap.parse_args()

    doc = Document(str(Path(args.docx)))
    n_para = n_tbl = n_head = n_blank = 0
    heads: list[str] = []
    leaks: list[tuple[str, str]] = []
    stars: list[str] = []
    table_shapes: list[tuple[int, int]] = []

    for item in iter_block_items(doc):
        if isinstance(item, Table):
            n_tbl += 1
            rows = len(item.rows)
            cols = len(item.columns)
            table_shapes.append((rows, cols))
            for row in item.rows:
                for cell in row.cells:
                    for p in cell.paragraphs:
                        for name, rx in LEAK_PATTERNS:
                            if rx.search(p.text):
                                leaks.append((name, p.text[:80]))
            continue

        n_para += 1
        text = item.text
        style = item.style.name if item.style is not None else ""
        if not text.strip():
            n_blank += 1
            continue
        code = is_code_paragraph(item)
        if style.startswith("Heading") or style == "Title":
            n_head += 1
            heads.append(f"[{style}] {text}")
        if not code:
            for name, rx in LEAK_PATTERNS:
                if rx.search(text):
                    leaks.append((name, text[:80]))
            if RE_STAR.search(text):
                stars.append(text)

    print(f"[qa] file      : {args.docx}")
    print(f"[qa] paragraphs: {n_para} (blank {n_blank})")
    print(f"[qa] headings  : {n_head}")
    print(f"[qa] tables    : {n_tbl} shapes={table_shapes}")
    print(f"[qa] images    : {len(doc.inline_shapes)}")
    print("[qa] ---- outline ----")
    for h in heads:
        print(f"    {h}")
    print(f"[qa] ---- leaked markdown: {len(leaks)} ----")
    for name, snippet in leaks[:40]:
        print(f"    {name}: {snippet}")

    # asterisks are either legitimate globs (results/*.csv) or unrendered italics
    star = stars
    print(f"[qa] ---- unrendered italics / stray '*': {len(star)} ----")
    for t in star[:20]:
        print(f"    {t[:110]}")

    # page setup
    sec = doc.sections[0]
    print(
        "[qa] page      : {:.1f} x {:.1f} cm, margins T{:.1f} B{:.1f} L{:.1f} R{:.1f} cm".format(
            sec.page_width.cm, sec.page_height.cm,
            sec.top_margin.cm, sec.bottom_margin.cm,
            sec.left_margin.cm, sec.right_margin.cm,
        )
    )
    normal = doc.styles["Normal"]
    print(
        "[qa] Normal    : font={} size={}pt spacing={}".format(
            normal.font.name, normal.font.size.pt if normal.font.size else None,
            normal.paragraph_format.line_spacing,
        )
    )

    # non-zero exit when Markdown leaked into the rendered document
    if leaks or star:
        print(f"[qa] FAILED    : {len(leaks)} leaked markdown, {len(star)} stray '*'")
        raise SystemExit(1)
    print("[qa] PASSED    : 0 leaked markdown, 0 stray '*'")


if __name__ == "__main__":
    main()
