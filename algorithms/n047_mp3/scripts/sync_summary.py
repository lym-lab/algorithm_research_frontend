"""Summarize measured results, counting missing detections as zero overlap."""
from collections import Counter
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt


ROOT = Path(__file__).resolve().parents[1] / 'results'
EDITS = ['mute_reencoded', 'substitution_reencoded', 'deletion_reencoded', 'insertion_reencoded']


def main():
    data = json.loads((ROOT / 'paper_sync_validation.json').read_text(encoding='utf-8'))
    rows = [row for sample in data['results'] for row in sample['rows']]
    groups = {name: [r for r in rows if r['scenario'] == name] for name in dict.fromkeys(r['scenario'] for r in rows)}
    controls = groups['unchanged'] + groups['benign_reencoded'] + groups['pcm_roundtrip']
    edits = [r for r in rows if r['scenario'] in EDITS]
    detected = sum(r['status'] == 'changed' for r in edits)
    intact = sum(r['status'] == 'intact' for r in controls)
    counts = {name: dict(Counter(r['status'] for r in group)) for name, group in groups.items()}
    result = {
        'profile': data['profile'], 'checks': len(rows), 'status_by_scenario': counts,
        'in_profile_checks': len(controls) + len(edits),
        'correct': detected + intact, 'false_alarms': sum(r['status'] == 'changed' for r in controls),
        'missed_or_unverified_edits': len(edits) - detected,
        'mean_time_iou': mean(r['time_iou'] for r in edits),
        'mean_iou_by_edit': {name: mean(r['time_iou'] for r in groups[name]) for name in EDITS},
        'mean_detection_s': mean(r['detection_s'] for r in rows),
        'mean_protection_s': mean(s['calibration_and_protection_s'] for s in data['results']),
        'snr_db': [s['snr_db'] for s in data['results']],
        'benign_algorithm2_flags': {
            name: [sum(r[k] for r in groups[name] if k in r)
                   for k in ('algorithm2_suspect_frames', 'algorithm2_compared_frames')]
            for name in ['benign_reencoded', 'pcm_roundtrip']},
    }
    output = json.dumps(result, indent=2)
    print(output)
    (ROOT / 'sync_summary.json').write_text(output + '\n', encoding='utf-8')
    values = [[r['time_iou'] for r in groups[name]] for name in EDITS]
    labels = [s['sample'].replace('1272-128104-', 'Speech ') for s in data['results']]
    fig, ax = plt.subplots(figsize=(10.5, 4.25), layout='constrained')
    ax.imshow(values, aspect='auto', cmap='GnBu', vmin=0, vmax=1)
    ax.set_yticks(range(len(EDITS)), ['Mute', 'Substitution', 'Deletion', 'Insertion'])
    ax.set_xticks(range(len(values[0])), [f'{label}\n{a:.2f}–{b:.2f} s' for label in labels
                                        for a, b in data['edit_pcm_ranges_s']], fontsize=9)
    for i, row in enumerate(values):
        for j, val in enumerate(row):
            ax.text(j, i, f'{val:.3f}', ha='center', va='center', color='white' if val > 0.75 else '#081b36')
    ax.set_title('N047    /    Localization IoU after 128 kbps re-encoding', loc='left', pad=16, weight='bold')
    ax.set_xlabel('Deletion on the original timeline. Other edits on the received timeline. Engineering extension.', labelpad=12)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.savefig(ROOT / 'sync_iou.png', dpi=155)


if __name__ == '__main__':
    main()
