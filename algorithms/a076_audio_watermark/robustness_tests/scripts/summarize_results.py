"""Generate a factual condition summary; failed recovery never gets a BER."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', type=Path)
    args = parser.parse_args()
    groups = defaultdict(list)
    with args.csv.open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            groups[row['condition']].append(row)
    lines = ['# 条件汇总', '',
             'BER 仅针对完整恢复 4096 位的测试；空值表示无法计算。定位指标来自相关匹配诊断，单独记录。', '',
             '| 条件 | 测试数 | 完整恢复数 | 定位正确数 / 有定位记录数 | 完整恢复时 BER 范围 |',
             '|---|---:|---:|---:|---|']
    for condition, rows in groups.items():
        good = [r for r in rows if r['status'] == 'ok']
        known = [r for r in rows if r['location_success'] != '']
        located = sum(r['location_success'] == 'True' for r in known)
        bers = [float(r['ber']) for r in good if r['ber'] != '']
        span = f'{min(bers):g}–{max(bers):g}' if bers else '无法计算'
        lines.append(f'| {condition} | {len(rows)} | {len(good)} | {located} / {len(known)} | {span} |')
    dest = args.csv.with_name('summary.md')
    dest.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(dest)


if __name__ == '__main__':
    main()
