"""Measure symbol errors against the sent packet after detection, for diagnosis only."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from n047 import paper_sync as sync
from n047.figure18 import receive
from n047.watermark import bit_value
from n047.mp3 import stream_bounds

ROOT = Path(__file__).resolve().parents[1]


def diagnose(path, case):
    key = json.loads((path/'experiment.key').read_text())
    sent = (path/'marked.mp3').read_bytes()
    start = stream_bounds(sent)[0]*8
    reference = [bit_value(sent, start+p) for p in key['positions']]
    target = path/(case+'.mp3')
    params = {}
    if case in ('insertion','deletion'):
        pcm = sync.decoded(target, key['channels'], 'ffmpeg')
        with TemporaryDirectory() as tmp:
            cut, pad, data = sync.align_edit(pcm,key,Path(tmp),'ffmpeg')
        params.update(cut_s=cut/key['sample_rate'], trim=pad)
    else:
        data = target.read_bytes()
    observed = list(sync.read_coordinates(receive(data),key['coordinates'],0))
    counts = []
    for begin in range(0,len(reference),255*8):
        lost, errors = 0,0
        for i in range(begin,min(len(reference),begin+255*8),8):
            chunk = observed[i:i+8]
            if None in chunk:
                lost += 1
            elif chunk != reference[i:i+8]:
                errors += 1
        counts.append(dict(erasures=lost, errors=errors, cost=lost+2*errors, budget=sync.PARITY_BYTES))
    return dict(sample=path.name, case=case, **params, blocks=counts)


if __name__ == '__main__':
    results = []
    for run in json.loads((ROOT/'results/table4.json').read_text())['runs']:
        if run['profile'] != 'sync':
            continue
        for row in run['rows']:
            if row['status'] == 'unverified':
                results.append(diagnose(ROOT/'.audit/table4/sync'/run['sample'], row['scenario']))
    print(results)
    (ROOT/'results/table4_diagnosis.json').write_text(json.dumps(results, indent=2)+'\n')
