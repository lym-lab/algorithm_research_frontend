"""从 PDF 提取文本。用法: python tools/extract_pdf.py <pdf> <out.txt>"""
import sys
from pypdf import PdfReader


def main() -> None:
    pdf, out_path = sys.argv[1], sys.argv[2]
    reader = PdfReader(pdf)
    chunks = []
    for i, page in enumerate(reader.pages):
        chunks.append(f"\n===== PAGE {i + 1} =====\n" + (page.extract_text() or ""))
    text = "".join(chunks)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"pages={len(reader.pages)} chars={len(text)} -> {out_path}")


if __name__ == "__main__":
    main()
