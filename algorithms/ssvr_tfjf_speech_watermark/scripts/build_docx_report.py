"""Build the Word version of the project report from ``docs/项目报告.md``.

    python scripts/build_docx_report.py --src docs/项目报告.md --out docs/项目报告_合并版.docx

Formatting follows the course convention: A4, 2.5 cm margins, 1.5 line
spacing, 宋体 五号 body text, 黑体 headings, three-line tables, figures
inserted where the Markdown references them.
"""

from __future__ import annotations

import argparse
import re
import textwrap
from pathlib import Path
from typing import List, Optional

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

BODY_FONT = "宋体"
HEAD_FONT = "黑体"
CODE_FONT = "Consolas"
BODY_SIZE = Pt(10.5)          # 五号
LINE_SPACING = 1.5

RE_HEADING = re.compile(r"^(#{1,4})\s+(.*)$")
RE_IMAGE = re.compile(r"^!\[(.*?)\]\((.*?)\)$")
RE_LIST = re.compile(r"^(\s*)([-*]|\d+\.)\s+(.*)$")
RE_TABLE_SEP = re.compile(r"^\|[\s:\-|]+\|$")
RE_INLINE = re.compile(r"(\*\*.+?\*\*|\*[^*\n]+\*|`[^`]+`|\[[^\]]+\]\([^)]+\))")
# a pipe that is escaped with a backslash must not split a table row
RE_ROW_SPLIT = re.compile(r"(?<!\\)\|")


# ---------------------------------------------------------------------------
# low-level helpers
# ---------------------------------------------------------------------------
def _set_east_asia(run_or_style, font_name: str) -> None:
    el = run_or_style._element
    rpr = el.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:eastAsia"), font_name)
    rfonts.set(qn("w:ascii"), font_name)
    rfonts.set(qn("w:hAnsi"), font_name)


def _style(doc: Document, name: str, font: str, size: Pt, bold: bool = False,
           space_before: Pt = Pt(0), space_after: Pt = Pt(6),
           line_spacing: float = LINE_SPACING):
    st = doc.styles[name]
    st.font.name = font
    st.font.size = size
    st.font.bold = bold
    _set_east_asia(st, font)
    pf = st.paragraph_format
    pf.space_before = space_before
    pf.space_after = space_after
    pf.line_spacing = line_spacing
    return st


def _add_hyperlink(paragraph, url: str, text: str, bold: bool = False,
                   italic: bool = False) -> None:
    part = paragraph.part
    r_id = part.relate_to(url, RT.HYPERLINK, is_external=True)
    link = OxmlElement("w:hyperlink")
    link.set(qn("r:id"), r_id)
    run = OxmlElement("w:r")
    rpr = OxmlElement("w:rPr")
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "0563C1")
    rpr.append(color)
    underline = OxmlElement("w:u")
    underline.set(qn("w:val"), "single")
    rpr.append(underline)
    if bold:
        rpr.append(OxmlElement("w:b"))
    if italic:
        rpr.append(OxmlElement("w:i"))
    run.append(rpr)
    t = OxmlElement("w:t")
    t.text = text
    run.append(t)
    link.append(run)
    paragraph._p.append(link)


def _add_inline(paragraph, text: str, bold: bool = False, italic: bool = False) -> None:
    """Render ``**bold**`` / ``*italic*`` / ``code`` / ``[text](url)`` in one paragraph.

    Nested markup is supported (``**[link](url)**``), because the outer span is
    re-parsed instead of being emitted as literal text.
    """
    for chunk in RE_INLINE.split(text):
        if not chunk:
            continue
        if chunk.startswith("**") and chunk.endswith("**") and len(chunk) > 4:
            _add_inline(paragraph, chunk[2:-2], bold=True, italic=italic)
        elif chunk.startswith("*") and chunk.endswith("*") and len(chunk) > 2:
            _add_inline(paragraph, chunk[1:-1], bold=bold, italic=True)
        elif chunk.startswith("`") and chunk.endswith("`") and len(chunk) > 2:
            run = paragraph.add_run(chunk[1:-1])
            run.font.name = CODE_FONT
            run.font.size = Pt(9.5)
            run.bold = bold
            run.italic = italic
            _set_east_asia(run, CODE_FONT)
        elif chunk.startswith("[") and "](" in chunk:
            label, url = chunk[1:-1].split("](", 1)
            _add_hyperlink(paragraph, url, label, bold=bold, italic=italic)
        else:
            run = paragraph.add_run(chunk)
            run.bold = bold
            run.italic = italic
            _set_east_asia(run, BODY_FONT)


def _cell_border(cell, edge: str, sz: int, color: str = "000000") -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    borders = tc_pr.find(qn("w:tcBorders"))
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tc_pr.append(borders)
    el = borders.find(qn(f"w:{edge}"))
    if el is None:
        el = OxmlElement(f"w:{edge}")
        borders.append(el)
    el.set(qn("w:val"), "single")
    el.set(qn("w:sz"), str(sz))
    el.set(qn("w:color"), color)


def _split_table_row(raw: str) -> List[str]:
    """Split one Markdown table row into cells.

    A pipe escaped as ``\\|`` (common inside shell pipelines and regexes) is
    part of the cell content and must not create a new column.
    """
    body = raw.strip()
    if body.startswith("|"):
        body = body[1:]
    if body.endswith("|") and not body.endswith("\\|"):
        body = body[:-1]
    cells = [c.strip().replace("\\|", "|") for c in RE_ROW_SPLIT.split(body)]
    return cells


def _three_line_table(doc: Document, rows: List[List[str]]):
    ncols = max(len(r) for r in rows)
    # wide tables get a smaller face so that A4 portrait stays readable
    size = Pt(9.5) if ncols <= 6 else Pt(8.5)

    table = doc.add_table(rows=len(rows), cols=len(rows[0]))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    table.style = "Table Grid"
    # remove every border, then draw the three lines
    tbl_pr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "none")
        borders.append(el)
    tbl_pr.append(borders)

    for r, row in enumerate(rows):
        for c, text in enumerate(row):
            cell = table.cell(r, c)
            cell.text = ""
            para = cell.paragraphs[0]
            para.paragraph_format.space_before = Pt(2)
            para.paragraph_format.space_after = Pt(2)
            para.paragraph_format.line_spacing = 1.15
            _add_inline(para, text)
            for run in para.runs:
                run.font.size = size
            if r == 0:
                for run in para.runs:
                    run.bold = True
    for c in range(len(rows[0])):
        _cell_border(table.cell(0, c), "top", 12)
        _cell_border(table.cell(0, c), "bottom", 6)
        _cell_border(table.cell(len(rows) - 1, c), "bottom", 12)
    return table


def _add_page_number_footer(section) -> None:
    """Centered ``PAGE`` field so Word paginates the report on its own."""
    para = section.footer.paragraphs[0]
    para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), "PAGE")
    run = OxmlElement("w:r")
    rpr = OxmlElement("w:rPr")
    rfonts = OxmlElement("w:rFonts")
    for attr in ("w:ascii", "w:hAnsi", "w:eastAsia"):
        rfonts.set(qn(attr), BODY_FONT)
    rpr.append(rfonts)
    sz = OxmlElement("w:sz")
    sz.set(qn("w:val"), "18")          # 9 pt
    rpr.append(sz)
    run.append(rpr)
    t = OxmlElement("w:t")
    t.text = "1"
    run.append(t)
    fld.append(run)
    para._p.append(fld)


def _shade(paragraph, fill: str = "F2F4F8") -> None:
    p_pr = paragraph._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    p_pr.append(shd)


# ---------------------------------------------------------------------------
# markdown -> docx
# ---------------------------------------------------------------------------
def _resolve_image(src: str, md_dir: Path, root: Path) -> Optional[Path]:
    for base in (md_dir, root, Path.cwd()):
        cand = (base / src).resolve()
        if cand.exists():
            return cand
    return None


def build(src: Path, out: Path, root: Path) -> None:
    doc = Document()

    # page setup
    for section in doc.sections:
        section.page_width = Cm(21.0)
        section.page_height = Cm(29.7)
        section.top_margin = Cm(2.5)
        section.bottom_margin = Cm(2.5)
        section.left_margin = Cm(2.5)
        section.right_margin = Cm(2.5)

    _style(doc, "Normal", BODY_FONT, BODY_SIZE)
    doc.styles["Normal"].paragraph_format.first_line_indent = Pt(21)
    _style(doc, "Title", HEAD_FONT, Pt(18), bold=True, space_after=Pt(12))
    _style(doc, "Heading 1", HEAD_FONT, Pt(14), bold=True,
           space_before=Pt(14), space_after=Pt(8))
    _style(doc, "Heading 2", HEAD_FONT, Pt(12), bold=True,
           space_before=Pt(10), space_after=Pt(6))
    _style(doc, "Heading 3", HEAD_FONT, Pt(11), bold=True,
           space_before=Pt(8), space_after=Pt(4))

    lines = src.read_text(encoding="utf-8").splitlines()
    md_dir = src.parent
    i = 0
    missing_images: List[str] = []

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        # fenced code ------------------------------------------------------
        if stripped.startswith("```"):
            i += 1
            buf: List[str] = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                buf.append(lines[i])
                i += 1
            i += 1
            para = doc.add_paragraph()
            para.paragraph_format.first_line_indent = Pt(0)
            para.paragraph_format.line_spacing = 1.05
            para.paragraph_format.space_after = Pt(8)
            _shade(para)
            run = para.add_run(textwrap.dedent("\n".join(buf)))
            run.font.name = CODE_FONT
            run.font.size = Pt(9)
            _set_east_asia(run, CODE_FONT)
            continue

        # blank ------------------------------------------------------------
        if not stripped:
            i += 1
            continue

        # horizontal rule ---------------------------------------------------
        if re.fullmatch(r"-{3,}", stripped):
            para = doc.add_paragraph()
            para.paragraph_format.first_line_indent = Pt(0)
            para.paragraph_format.space_after = Pt(4)
            p_pr = para._p.get_or_add_pPr()
            borders = OxmlElement("w:pBdr")
            bottom = OxmlElement("w:bottom")
            bottom.set(qn("w:val"), "single")
            bottom.set(qn("w:sz"), "6")
            bottom.set(qn("w:color"), "999999")
            borders.append(bottom)
            p_pr.append(borders)
            i += 1
            continue

        # image -------------------------------------------------------------
        m = RE_IMAGE.match(stripped)
        if m:
            alt, path = m.group(1), m.group(2)
            img = _resolve_image(path, md_dir, root)
            if img is not None:
                para = doc.add_paragraph()
                para.alignment = WD_ALIGN_PARAGRAPH.CENTER
                para.paragraph_format.first_line_indent = Pt(0)
                para.add_run().add_picture(str(img), width=Cm(15.5))
                cap = doc.add_paragraph()
                cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                cap.paragraph_format.first_line_indent = Pt(0)
                run = cap.add_run(alt)
                run.font.size = Pt(9.5)
                _set_east_asia(run, BODY_FONT)
            else:
                missing_images.append(path)
            i += 1
            continue

        # heading -----------------------------------------------------------
        m = RE_HEADING.match(stripped)
        if m:
            level = len(m.group(1))
            text = m.group(2).strip()
            if level == 1:
                para = doc.add_paragraph(style="Title")
                para.alignment = WD_ALIGN_PARAGRAPH.CENTER
                para.paragraph_format.first_line_indent = Pt(0)
                _add_inline(para, text)
                for run in para.runs:
                    run.bold = True
                    _set_east_asia(run, HEAD_FONT)
            else:
                para = doc.add_paragraph(style=f"Heading {min(level - 1, 3)}")
                para.paragraph_format.first_line_indent = Pt(0)
                _add_inline(para, text)
                for run in para.runs:
                    run.bold = True
                    _set_east_asia(run, HEAD_FONT)
            i += 1
            continue

        # table -------------------------------------------------------------
        if stripped.startswith("|"):
            rows: List[List[str]] = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                raw = lines[i].strip()
                if not RE_TABLE_SEP.match(raw):
                    cells = _split_table_row(raw)
                    rows.append(cells)
                i += 1
            if rows:
                width = max(len(r) for r in rows)
                rows = [r + [""] * (width - len(r)) for r in rows]
                _three_line_table(doc, rows)
                doc.add_paragraph().paragraph_format.space_after = Pt(2)
            continue

        # list --------------------------------------------------------------
        m = RE_LIST.match(line)
        if m:
            indent, marker, text = m.group(1), m.group(2), m.group(3)
            hang = 15 if marker in "-*" else 12
            para = doc.add_paragraph()
            para.paragraph_format.left_indent = Pt(21 + 14 * (len(indent) // 2) + hang)
            para.paragraph_format.first_line_indent = Pt(-hang)
            bullet = "• " if marker in "-*" else f"{marker} "
            run = para.add_run(bullet)
            _set_east_asia(run, BODY_FONT)
            i += 1
            # indented continuation lines belong to the same item
            parts = [text]
            while i < len(lines):
                nxt = lines[i]
                s = nxt.strip()
                if (not s or not nxt[:1].isspace()
                        or s.startswith(("#", "|", ">", "```", "!["))
                        or RE_LIST.match(nxt)):
                    break
                parts.append(s)
                i += 1
            # one call so that markup may span the wrapped lines
            _add_inline(para, " ".join(parts))
            continue

        # blockquote ---------------------------------------------------------
        if stripped.startswith(">"):
            buf: List[str] = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                buf.append(lines[i].strip().lstrip(">").strip())
                i += 1
            para = doc.add_paragraph()
            para.paragraph_format.first_line_indent = Pt(0)
            para.paragraph_format.left_indent = Pt(14)
            in_fence = False
            for k, text in enumerate(buf):
                if k:
                    para.add_run().add_break()
                if text.startswith("```"):
                    in_fence = not in_fence
                    continue
                if in_fence:
                    # fenced code nested in a quote: emit it verbatim in a
                    # monospace run so no backtick ever leaks into the text
                    run = para.add_run(text)
                    run.font.name = CODE_FONT
                    run.font.size = Pt(9.5)
                else:
                    _add_inline(para, text)
            for r in para.runs:
                r.font.size = Pt(9.5)
                r.font.color.rgb = RGBColor(0x55, 0x55, 0x55)
            continue

        # paragraph ----------------------------------------------------------
        buf = [stripped]
        i += 1
        while i < len(lines):
            nxt = lines[i].strip()
            if (not nxt or nxt.startswith(("#", "|", ">", "```", "-", "*"))
                    or re.match(r"^\d+\.\s", nxt) or nxt.startswith("![")):
                break
            buf.append(nxt)
            i += 1
        para = doc.add_paragraph()
        _add_inline(para, " ".join(buf))

    for section in doc.sections:
        _add_page_number_footer(section)

    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out))
    print(f"[docx] {out} ({out.stat().st_size / 1024:.1f} KiB)")
    if missing_images:
        print(f"[docx] missing images: {', '.join(missing_images)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="docs/项目报告.md")
    ap.add_argument("--out", default="docs/项目报告_合并版.docx")
    args = ap.parse_args()

    src = Path(args.src)
    root = src.resolve().parents[1] if src.resolve().parent.name == "docs" else Path.cwd()
    build(src, Path(args.out), root)


if __name__ == "__main__":
    main()
