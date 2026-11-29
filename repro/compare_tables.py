"""Compare the printed values of the supplied arXiv v1 PDF with the generated CSVs."""

import argparse
import csv
import re
from decimal import Decimal
from pathlib import Path

import pymupdf

from report import write_csv


def printed_rows(page, width):
    groups = []
    for x, y, _, _, token, *_ in sorted(page.get_text("words"), key=lambda item: (item[1], item[0])):
        value = token.replace("−", "-")
        if not re.fullmatch(r"-?\d+\.\d{2}", value):
            continue
        if not groups or y - groups[-1][0] >= 2:
            groups.append((y, []))
        groups[-1][1].append((x, value))
    return [[v for _, v in sorted(cells)] for _, cells in groups if len(cells) == width]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("paper", type=Path)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    with pymupdf.open(args.paper) as document:
        robust = printed_rows(document[3], 12)
        tables = {"I": robust[:7], "II": robust[7:], "III": printed_rows(document[4], 4),
                  "IV": printed_rows(document[5], 4)}
    expected = {"I": 7, "II": 16, "III": 6, "IV": 4}
    rows = []
    for label, reference in tables.items():
        with (args.results / f"Table_{label}.csv").open(encoding="utf8", newline="") as stream:
            headers, *measured = csv.reader(stream)
        if len(reference) != expected[label] or len(measured) != len(reference):
            raise ValueError(f"Unexpected layout in Table {label}")
        if label == "III":
            if [r[0] for r in measured] != ["WavMark", "TimbreWM", "AudioSeal", "VoiceMark", "WMCodec", "Ours"]:
                raise ValueError("Table III method order differs from the v1 PDF")
        for data, original in zip(measured, reference, strict=True):
            for column, observed, published in zip(headers[1:], data[1:], original, strict=True):
                delta = str(Decimal(observed) - Decimal(published)) if observed else ""
                rows.append([label, data[0], column, published, observed, delta])
    write_csv(args.results / "paper_comparison.csv",
              ["Table", "Row", "Column", "Paper", "Reproduction", "Difference (reproduction - paper)"], rows)
    filled = [r for r in rows if r[4]]
    print(f"{len(rows)} reference cells, {len(filled)} measured, "
          f"{sum(Decimal(r[5]) == 0 for r in filled)} equal at the paper's displayed precision.")


if __name__ == "__main__":
    main()
