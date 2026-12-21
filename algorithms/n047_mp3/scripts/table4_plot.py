"""Visualize measured localization, abstentions and signal fidelity."""
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

ROOT = Path(__file__).resolve().parents[1]/'results'


def main():
    groups = []
    for file in ['table4_magnitude.json','table4_transfer.json']:
        runs = json.loads((ROOT/file).read_text())['runs']
        for p in ('sync','sync4'):
            selected = [r for r in runs if r['profile']==p]
            edits = [t for r in selected for t in r['rows'] if t['truth_s']]
            controls = [t for r in selected for t in r['rows'] if not t['truth_s']]
            print(file, p, 'detected', sum(t['status']=='changed' for t in edits),
                  'control intact',sum(t['status']=='intact' for t in controls),
                  'mean IoU, abstention=0',mean(t.get('frame_iou',0) for t in edits),
                  'SNR',mean(r['snr_db'] for r in selected))
        groups += runs
    fig, (left,right) = plt.subplots(1,2,figsize=(11,5.5),layout='constrained',width_ratios=(1.4,1))
    cmap = LinearSegmentedColormap.from_list('score',['#fbefd3','#138477'])
    cmap.set_bad('#f2cdc6')
    matrix = []
    for first, second in zip(groups[::2],groups[1::2]):
        matrix.append([r.get('frame_iou', np.nan) for group in (first,second)
                       for r in group['rows'] if r['truth_s']])
    left.imshow(matrix,cmap=cmap,aspect='auto',vmin=.5,vmax=1)
    for i,row in enumerate(matrix):
        for j,x in enumerate(row):
            left.text(j,i,'N/A' if np.isnan(x) else f'{x:.2f}',ha='center',va='center',
                      color='white' if x>.8 else '#662e24',fontsize=9)
    names = ['Voice 1','Voice 2','Voice 3','Music','Voice 4','Voice 5','Voice 6']
    left.set_yticks(range(7),names)
    left.set_xticks(range(8),['Mute','Del','Ins','Sub']*2)
    left.axvline(3.5,color='white',lw=4)
    left.axhline(3.5,color='white',lw=4)
    left.set_title('Frame IoU     |     preference 2                 preference 4',pad=12,fontsize=12)
    left.set_xlabel('N/A = watermark could not be recovered',labelpad=10)
    for j,c in enumerate(('#215081','#138477')):
        values = [r['snr_db'] for r in groups[j::2]]
        right.scatter(values,range(7),s=55,color=c,label=f'Preference {2+2*j}')
    for i,(a,b) in enumerate(zip(groups[::2],groups[1::2])):
        right.plot([a['snr_db'],b['snr_db']],[i,i],color='#aabbc5',lw=1,zorder=0)
    right.set_yticks(range(7),names)
    right.set_ylim(6.5,-.5)
    right.axhline(3.5,color='#aabbc5',lw=1)
    right.set_title('PCM signal-to-noise ratio (dB)',pad=12,fontsize=12)
    right.legend(loc='upper center',bbox_to_anchor=(.5,-.08),ncols=2,frameon=False,fontsize=9)
    for ax in (left,right):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=7)
    fig.suptitle('N047    /    Table 4 edit windows on substitute audio    •    enhanced method',fontsize=15)
    fig.savefig(ROOT/'table4.png',dpi=155)
    plt.close(fig)


if __name__ == '__main__':
    main()
