"""Static report figures. Reads measured CSV only; never fabricates failed BER."""
import csv
from pathlib import Path
import os
cache = Path.cwd() / 'work/matplotlib-cache'
cache.mkdir(parents=True, exist_ok=True)
os.environ.setdefault('MPLCONFIGDIR', str(cache.resolve()))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    font = Path('C:/Windows/Fonts/msyh.ttc')
    if font.exists():
        name = FontProperties(fname=str(font)).get_name()
        plt.rcParams['font.family'] = name
    plt.rcParams.update({'axes.unicode_minus': False, 'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'savefig.dpi': 180})
    with (ROOT / 'condition_summary.csv').open(encoding='utf-8-sig') as f:
        summary = list(csv.DictReader(f))
    with (ROOT / 'results.csv').open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    labels = [s['condition'] for s in summary]
    x = np.arange(len(labels))
    dest = ROOT / 'figures'
    dest.mkdir(exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(12.8, 8.0), layout='constrained')
    recoveries = [int(s['full_recovery']) for s in summary]
    axes[0].bar(x, recoveries, color='#246b8f', width=0.65)
    for i, value in enumerate(recoveries):
        axes[0].text(i, value + 0.4, f'{value}/30', ha='center', fontsize=9)
    axes[0].set(ylim=(0, 33), ylabel='完整恢复次数', title='五段真实音频的水印恢复结果 每条件 30 组裁剪样例')
    axes[0].set_xticks(x, labels, rotation=35, ha='right', fontsize=9)
    axes[0].grid(axis='y', alpha=0.2)
    bottom = np.zeros(len(labels))
    for field, label, color in [('location_correct', '起点估计正确', '#357f66'),
                                ('location_wrong', '起点估计有偏差', '#bf6d2f'),
                                ('location_unknown', '无达阈值候选 无法估计', '#b5bcc4')]:
        values = np.array([int(s[field]) for s in summary])
        axes[1].bar(x, values, bottom=bottom, label=label, color=color, width=0.65)
        bottom += values
    axes[1].set(ylim=(0, 33), ylabel='样例数', title='相关候选起点诊断 正确 偏差 未知分开统计')
    axes[1].set_xticks(x, labels, rotation=35, ha='right', fontsize=9)
    axes[1].legend(loc='upper left', bbox_to_anchor=(1.01, 1), fontsize=9)
    fig.savefig(dest / 'recovery_and_location.png')
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9.4, 5.1), layout='constrained')
    rates = [32, 64, 128, 192, 320]
    for sample in sorted({r['sample'] for r in rows}):
        medians = []
        for rate in rates:
            values = [float(r['correlation_peak']) for r in rows
                      if r['sample'] == sample and r['condition'] == f'mp3_{rate}' and r['correlation_peak']]
            medians.append(float(np.median(values)) if values else np.nan)
        ax.plot(rates, medians, marker='o', label=sample)
    ax.axhline(0.98, color='#b55245', linestyle='--', linewidth=1.2, label='原相关阈值 0.98')
    ax.set(xlabel='MP3 比特率 kbps', ylabel='最高段相关值的中位数',
           title='MP3 比特率与相关值 每段音频对六种裁剪取中位数')
    ax.set_xticks(rates)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2)
    fig.savefig(dest / 'mp3_correlation.png')
    plt.close(fig)
    direct_file = ROOT / 'diagnostics/aligned_feature/aligned_direct_ber.csv'
    if direct_file.exists():
        with direct_file.open(encoding='utf-8-sig') as stream:
            direct = list(csv.DictReader(stream))
        fig, ax = plt.subplots(figsize=(9.4, 5.1), layout='constrained')
        for sample in sorted({r['sample'] for r in direct}):
            values = []
            for rate in rates:
                row = next(r for r in direct if r['sample'] == sample and r['condition'] == f'mp3_{rate}')
                values.append(float(row['aligned_direct_ber']) if row['aligned_direct_ber'] != '' else np.nan)
            ax.plot(rates, values, marker='o', label=sample)
        ax.set(xlabel='MP3 比特率 kbps', ylabel='帧0对齐假设下的直接提取 BER', ylim=(-0.02, 0.65),
               title='全长起点对齐假设下的直接提取诊断 非裁剪恢复主结果')
        ax.set_xticks(rates)
        ax.legend(fontsize=9)
        ax.grid(alpha=0.2)
        fig.savefig(dest / 'aligned_direct_ber.png')
        plt.close(fig)
    variant_file = ROOT / 'variant_verification.json'
    if variant_file.exists():
        import json
        variant = json.loads(variant_file.read_text())['conditions']
        labels = list(variant)
        positions = np.arange(len(labels))
        fig, ax = plt.subplots(figsize=(8.4, 4.8), layout='constrained')
        for offset, field, label, color in [(-0.18, 'original_full_recovery', '原容差 0.1', '#6d7c8c'),
                                            (0.18, 'candidate_full_recovery', '候选容差 0.3', '#357f66')]:
            values = [variant[k][field] for k in labels]
            ax.bar(positions + offset, values, width=0.32, label=label, color=color)
            for position, value in zip(positions + offset, values):
                ax.text(position, value + 0.08, f'{value}/5', ha='center')
        ax.set(ylim=(0, 5.8), ylabel='完整恢复次数', title='T04 残差容差探索性对照 同五份输入 非留出验证')
        ax.set_xticks(positions, labels)
        ax.legend()
        ax.grid(axis='y', alpha=0.2)
        fig.savefig(dest / 'residual_tolerance_comparison.png')
        plt.close(fig)
    extended = ROOT / 'variant_all_crops_verification.json'
    if extended.exists():
        import json
        values = json.loads(extended.read_text())['by_crop']
        labels = list(values)
        positions = np.arange(len(labels))
        fig, ax = plt.subplots(figsize=(9.4, 4.8), layout='constrained')
        for offset, field, label, color in [(-0.18, 'original_full_recovery', '原容差 0.1', '#6d7c8c'),
                                            (0.18, 'candidate_full_recovery', '候选容差 0.3', '#357f66')]:
            counts = [values[k][field] for k in labels]
            ax.bar(positions + offset, counts, width=0.32, label=label, color=color)
            for position, count in zip(positions + offset, counts):
                ax.text(position, count + 0.08, f'{count}/5', ha='center')
        ax.set(ylim=(0, 5.8), ylabel='完整恢复次数', title='MP3 320 kbps 六种裁剪对照 同五份输入 非留出验证')
        ax.set_xticks(positions, labels)
        ax.legend(loc='upper right')
        ax.grid(axis='y', alpha=0.2)
        fig.savefig(dest / 'residual_tolerance_all_crops.png')
        plt.close(fig)
    print(dest)


if __name__ == '__main__':
    main()
