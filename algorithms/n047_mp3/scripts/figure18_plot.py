"""Plot fixed-budget synchronization and the paper's one-bit capacity check."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / 'results'


def main():
    data = json.loads((ROOT/'figure18.json').read_text(encoding='utf-8'))
    rows = data['rows']
    cuts = data['cuts']
    names = [r['sample'].replace('1272-128104-', 'Voice ') for r in rows]
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.8), layout='constrained')
    x = np.arange(len(rows))
    for i, (k, label, color) in enumerate([('frames', 'One bit per frame (upper bound)', '#14897f'),
                                          ('payload_bits', 'Full Huffman payload', '#214d80')]):
        bars = left.barh(x + 0.17*(2*i-1), [r['capacity'][k] for r in rows], height=.32,
                         color=color, label=label)
        left.bar_label(bars, padding=4, fontsize=9)
    left.set_yticks(x, names)
    left.set_xlim(0, 5000)
    left.invert_yaxis()
    left.set_xlabel('Bits per file')
    left.set_title('A    /    Capacity on the original clips', loc='left', weight='bold', pad=14)
    left.legend(loc='upper right', frameon=False, fontsize=9)
    for scenario, label, color in [('benign', 'Re-encode', '#214d80'), ('mute', 'Mute + re-encode', '#bc582b')]:
        values = np.array([[t['physical']['nc'] for t in c['trials']]
                           for r in rows for c in r['cases'] if c['scenario'] == scenario])
        pos = np.arange(len(cuts))
        right.plot(pos, values.mean(axis=0), 'o-', label=label, color=color)
        right.fill_between(pos, values.min(axis=0), values.max(axis=0), alpha=.15, color=color)
    right.set_ylim(.4, 1.02)
    right.set_xticks(pos, [str(n) for n in cuts])
    right.set_xlabel('Leading PCM samples removed per channel')
    right.set_ylabel('NC at original bit positions')
    right.set_title('B    /    Correlation after reconstruction', loc='left', weight='bold', pad=14)
    right.axhline(0.9, color='#777777', ls='--', lw=1)
    right.text(0, 0.92, 'Synchronization threshold   0.90', color='#485460', fontsize=9)
    right.legend(frameon=False, loc='center', title='Mean and range over four files', fontsize=9)
    for ax in (left, right):
        ax.spines[['top', 'right']].set_visible(False)
    fig.savefig(ROOT/'figure18.png', dpi=155)


if __name__ == '__main__':
    main()
