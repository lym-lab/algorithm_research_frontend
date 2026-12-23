import json

import matplotlib
matplotlib.use('Agg')
import numpy as np
import soundfile as sf
import torch
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from .stft import STFT
from .transforms import DifferentiableChannelSimulation

BLUE, TEAL, RED = '#345494', '#008679', '#cf552e'


def plot_sample_analysis(output_path, clean_wav, wm_wav, sample_rate, mask,
                         target_bits, pred_bits, metadata):
    fig = Figure(figsize=(13, 7.5), layout='constrained')
    (wave, spec), (heat, grid) = fig.subplots(2, 2)
    clean, marked = np.asarray(clean_wav), np.asarray(wm_wav)
    duration = len(clean) / sample_rate
    step = max(1, len(clean) // 60000)
    time = np.arange(0, len(clean), step) / sample_rate
    wave.plot(time, clean[::step], color=BLUE, lw=.6, label='Input')
    if mask is not None:
        wave.plot(time, marked[::step], color=TEAL, lw=.5, alpha=.7, label='Watermarked')
        wave.plot(time, 10 * (marked[::step] - clean[::step]), color=RED, lw=.5, label='10× residual')
    wave.set(title='(a)  Waveform', xlabel='Time (s)', ylabel='Amplitude', xlim=(0, duration))
    wave.legend(ncol=3, fontsize=8)
    mag = STFT()(torch.as_tensor(clean)[None])[0].abs().numpy()
    db = 20 * np.log10(np.maximum(mag, 1e-8))
    options = dict(aspect='auto', origin='lower', extent=(0, duration, 0, sample_rate / 2000))
    image = spec.imshow(db - db.max(), cmap='magma', vmin=-90, vmax=0, **options)
    fig.colorbar(image, ax=spec, label='dB re peak')
    spec.set(title='(b)  Input spectrum', xlabel='Time (s)', ylabel='Frequency (kHz)')
    heat.set_title('(c)  Multiplicative mask M(t, f)  ·  white = unchanged')
    if mask is None:
        heat.axis('off')
        heat.text(.5, .5, 'Detection only · mask unavailable', ha='center')
    else:
        values = np.asarray(mask).T
        width = max(.001, np.percentile(abs(values - 1), 99))
        image = heat.imshow(values, cmap='RdBu_r', vmin=1-width, vmax=1+width, **options)
        fig.colorbar(image, ax=heat, label='Gain')
        heat.set(xlabel='Time (s)', ylabel='Frequency (kHz)')
    grid.axis('off')
    grid.set_title('(d)  Key agreement  ·  512 bits')
    if pred_bits is not None and target_bits is not None:
        match = np.equal(target_bits, pred_bits).reshape(16, 32)
        inset = grid.inset_axes([0, .16, .58, .7])
        inset.imshow(match, cmap=ListedColormap([RED, TEAL]), vmin=0, vmax=1, interpolation='nearest')
        inset.axis('off')
        grid.legend(handles=[Patch(color=TEAL, label='Match'), Patch(color=RED, label='Mismatch')],
                    loc='lower left', ncol=2, frameon=False)
    else:
        grid.text(.25, .5, 'Verification skipped', ha='center')
    lines = []
    for key, label in zip(('mode', 'key_id', 'score', 'threshold', 'detected', 'ber', 'snr_db', 'pesq'),
                          ('Mode', 'Key ID', 'Score S', 'Threshold', 'Detected', 'BER', 'SNR (dB)', 'WB-PESQ')):
        value = metadata.get(key)
        value = f'{value:.4f}' if isinstance(value, float) else '—' if value is None else str(value)
        lines.append(f'{label}  {value}')
    grid.text(.60, .5, '\n'.join(lines), va='center', linespacing=1.6, fontsize=9)
    attack = metadata.get('attack_type', 'none')
    heading = 'MaskMark' if metadata.get('checkpoint_loaded', True) else 'MaskMark   /   Untrained demonstration'
    if attack not in ('none', 'clean'):
        heading += f'   /   Channel: {attack}   ·   spectra and quality before channel'
    fig.suptitle(heading)
    fig.savefig(output_path, dpi=200)


def roc(pos_scores, neg_scores):
    # Count ties at the same operating point.
    pos, neg = np.sort(pos_scores), np.sort(neg_scores)
    cut = np.r_[np.inf, np.unique(np.r_[pos, neg])[::-1]]
    x = 1 - np.searchsorted(neg, cut) / len(neg)
    y = 1 - np.searchsorted(pos, cut) / len(pos)
    return x, y, float(np.sum(np.diff(x) * (y[1:] + y[:-1]) / 2))


def plot_roc_and_scores(output_path, pos_scores, neg_scores, threshold, title):
    fig = Figure(figsize=(10, 4), layout='constrained')
    fig.suptitle(title)
    hist, curve = fig.subplots(1, 2)
    bins = np.histogram_bin_edges(np.r_[pos_scores, neg_scores], bins=24)
    hist.hist(neg_scores, bins, color=BLUE, alpha=.7, label='Unwatermarked')
    hist.hist(pos_scores, bins, color=TEAL, alpha=.7, label='Watermarked')
    hist.axvline(threshold, color=RED, ls='--', label=f'τ = {threshold:.4f}')
    hist.set(xlabel='Best window score', ylabel='Clips', title='Score distribution')
    hist.legend()
    x, y, auc = roc(pos_scores, neg_scores)
    tpr = np.mean(np.asarray(pos_scores) >= threshold)
    curve.plot([0, 1], [0, 1], ':', color='gray')
    curve.plot(x, y, color=TEAL, label=f'AUC  {auc:.4f}')
    curve.scatter(np.mean(np.asarray(neg_scores) >= threshold), tpr, color=RED,
                  label=f'TPR @ 1% FPR  {tpr:.1%}')
    curve.set(xlabel='False positive rate', ylabel='True positive rate', title='ROC')
    curve.legend(loc='lower right')
    fig.savefig(output_path, dpi=200)


def plot_robustness_bars(output_path, results_by_transform, title):
    colors = {'Clean': BLUE, 'Seen': TEAL, 'Unseen': RED}
    fig = Figure(figsize=(10, 3 + .32 * len(results_by_transform)), layout='constrained')
    ax = fig.subplots()
    for name, row in results_by_transform.items():
        group = 'Clean' if name == 'clean' else 'Seen' if name in DifferentiableChannelSimulation.names else 'Unseen'
        value = row['tpr@1.00%fpr'] if isinstance(row, dict) else row
        bars = ax.barh(name, 100 * value, color=colors[group])
        ax.bar_label(bars, fmt='%.1f%%', padding=4)
    ax.invert_yaxis()
    ax.set(title=title, xlim=(0, 112), xlabel='TPR at 1% FPR (%)')
    ax.legend(handles=[Patch(color=c, label=g) for g, c in colors.items()],
              loc='upper center', bbox_to_anchor=(.5, -.2), ncol=3, frameon=False)
    fig.savefig(output_path, dpi=200)


def save_artifacts(folder, result):
    report = result['report']
    sf.write(folder / 'output.wav', result['waveform'].numpy(), result['sample_rate'], subtype='FLOAT')
    plot_sample_analysis(folder / 'analysis.png', result['clean_wav'], result['wm_wav'],
                         result['sample_rate'], result['mask'], report.get('target_bits'),
                         report.get('pred_bits'), report)
    (folder / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf8')
