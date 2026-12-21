"""Recompute test predictions from a saved run. Use the matching features cache."""
import csv, sys
from pathlib import Path
import torch
from train import Privacy, Probe, split

torch.set_num_threads(4)
root = Path(sys.argv[1])
def load(path):
    return torch.load(path,map_location='cpu',weights_only=True)

x,ids,meta = load(sys.argv[2] if len(sys.argv)>2 else 'features.pt')
setup = load(root/'setup.pt')
idx = split(ids)[2]
x = (x[idx]-setup['mean'])/setup['std']
target = setup['random_ids'][idx]
with (root/'results.csv').open() as f:
    rows = list(csv.DictReader(f))
assert len(rows)==4
with torch.no_grad():
    for row in rows:
        name = row['mode']
        z = x
        if name!='raw':
            model = Privacy(x.size(-1)).eval()
            key = 'private' if name=='single' else name
            model.load_state_dict(load(root/(key+'.pt')))
            cond = dict(private=target,single=target[:,:1].expand_as(target),
                        no_id=torch.zeros_like(target))[name]
            z = model(x,cond)
        for task,classes in enumerate((10,6)):
            probe = Probe(x.size(-1),classes).eval()
            probe.load_state_dict(load(root/f'{name}_{task}.pt'))
            truth,pred = load(root/f'{name}_{task}_test.pt')
            assert torch.equal(truth,ids[idx])
            score = (pred==truth[:,task]).float().mean().item()*100
            assert abs(score-float(row[['digit_pct','source_speaker_pct'][task]]))<.001
            diff = (probe(z).argmax(1)!=pred).sum().item()
            print(name,task,'replay differences',diff)
            if diff:
                raise ValueError('Check features, device precision and checkpoint')
