import argparse, csv, json, platform, time
from pathlib import Path
import torch
from torch import nn

def split(ids):
    i = ids[:,2]
    return tuple(torch.where(m)[0] for m in (i>=10,(i>=5)&(i<10),i<5))

def pairs(labels):
    # Uniform draw over eligible utterances for each training source.
    d,s = labels[:,:2].T
    return ((d[:,None]==d)&(s[:,None]!=s)).float().multinomial(1).flatten()

class Privacy(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.spk = nn.Embedding(6,16)
        self.layer = nn.Embedding(12,16)
        self.project = nn.Linear(dim,96)
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(128,4,256,batch_first=True),2,
            enable_nested_tensor=False)
        self.out = nn.Linear(128,dim)

    def forward(self,x,target):
        layer = self.layer.weight.expand(len(x),-1,-1)
        h = torch.cat([self.project(x),self.spk(target),layer],-1)
        return self.out(self.encoder(h))

class Probe(nn.Module):
    def __init__(self,dim,classes):
        super().__init__()
        self.mix = nn.Parameter(torch.zeros(12))
        self.head = nn.Sequential(nn.Linear(dim,128),nn.ReLU(),nn.Dropout(.2),
                                  nn.Linear(128,64),nn.ReLU(),nn.Linear(64,classes))

    def forward(self,x):
        return self.head((x*self.mix.softmax(0)[None,:,None]).sum(1))

def fit(model, x, y, train, val, epochs, path, target=None):
    opt = torch.optim.AdamW(model.parameters(),lr=.001)
    loss = nn.CrossEntropyLoss() if target is None else nn.MSELoss()
    def predict(idx):
        return model(x[idx]) if target is None else model(x[idx],target[idx])
    best = float('inf')
    with path.with_suffix('.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['epoch','train_loss','val_loss'])
        for e in range(epochs):
            total = 0
            model.train()
            for idx in train[torch.randperm(len(train),device=x.device)].split(64):
                opt.zero_grad()
                err = loss(predict(idx),y[idx])
                err.backward()
                opt.step()
                total += err.detach()*len(idx)
            model.eval()
            with torch.no_grad():
                score = loss(predict(val),y[val]).item()
            writer.writerow([e+1,float(total)/len(train),score])
            if score < best:
                best = score
                torch.save(model.state_dict(),path)
    if not best < float('inf'):
        raise RuntimeError('No finite validation loss')
    model.load_state_dict(torch.load(path,weights_only=True))
    return model.eval()

def run(args):
    torch.set_num_threads(4)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    x, ids, meta = torch.load(args.cache,map_location='cpu',weights_only=True)
    x, ids = x.to(device), ids.to(device)
    tr, va, te = split(ids)
    folder = Path(args.out)
    folder.mkdir(parents=True,exist_ok=False)
    mean = x[tr].mean(0)
    std = x[tr].std(0).clamp_min(1e-5)
    x = (x-mean)/std
    torch.manual_seed(args.seed)
    partner = torch.arange(len(x),device=device)
    for ix in (tr,va):
        partner[ix] = ix[pairs(ids[ix])]
    target = ids[partner,1,None].expand(-1,12)
    # Independent of source at inference, so even the true identity can be drawn.
    random_ids = torch.randint(6,(len(x),12),device=device)
    torch.save(dict(mean=mean,std=std,partner=partner,random_ids=random_ids),folder/'setup.pt')
    info = dict(args=vars(args),features=meta,system=platform.platform(),
                python=platform.python_version(),torch=str(torch.__version__),
                device=torch.cuda.get_device_name() if device=='cuda' else 'cpu',
                split=list(map(len,(tr,va,te))))
    (folder/'config.json').write_text(json.dumps(info,indent=2))
    rows = []
    for mode in ('raw','private','single','no_id'):
        start = time.perf_counter()
        if mode=='raw':
            z = x
        else:
            if mode!='single':
                torch.manual_seed(args.seed)
                net = fit(Privacy(x.size(-1)).to(device),x,x[partner],tr,va,args.epochs,
                          folder/(mode+'.pt'),target if mode=='private' else torch.zeros_like(target))
            cond = random_ids if mode=='private' else random_ids[:,:1].expand_as(target)
            if mode=='no_id':
                cond = torch.zeros_like(target)
            with torch.no_grad():
                z = torch.cat([net(a,b) for a,b in zip(x.split(64),cond.split(64))])
        scores = []
        for task, classes in enumerate((10,6)):
            torch.manual_seed(args.seed+task)
            clf = fit(Probe(z.size(-1),classes).to(device),z,ids[:,task],tr,va,
                      args.probe_epochs,folder/f'{mode}_{task}.pt')
            with torch.no_grad():
                pred = clf(z[te]).argmax(1)
                scores.append(round(100*(pred==ids[te,task]).float().mean().item(),3))
                torch.save((ids[te],pred),folder/f'{mode}_{task}_test.pt')
        rows.append([mode,*scores,round(time.perf_counter()-start,2)])
        print(rows[-1],flush=True)
        with (folder/'results.csv').open('w',newline='') as f:
            w = csv.writer(f)
            w.writerow(['mode','digit_pct','source_speaker_pct','seconds'])
            w.writerows(rows)
        chart(folder,rows)

def chart(folder, rows):
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="780" height="370" font-family="Arial" font-size="16">',
           '<rect width="100%" height="100%" fill="white"/>',
           '<text x="20" y="30" fill="#006b67">Digit accuracy (%) ↑</text>',
           '<text x="290" y="30" fill="#ac4215">Source speaker accuracy (%) ↓</text>']
    for i,(name,a,b,_) in enumerate(rows):
        y = 60+76*i
        svg.append(f'<text x="20" y="{y+26}">{name}</text>')
        for value,color in [(a,'#006b67'),(b,'#ac4215')]:
            svg.append(f'<rect x="110" y="{y}" width="{value*5.7}" height="20" fill="{color}"/>')
            svg.append(f'<text x="{118+value*5.7}" y="{y+16}">{value:.2f}</text>')
            y += 25
    (folder/'accuracy.svg').write_text(''.join(svg)+'</svg>',encoding='utf8')

if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--cache',default='features.pt')
    p.add_argument('--out',default='run42')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--epochs',type=int,default=20)
    p.add_argument('--probe-epochs',type=int,default=15)
    run(p.parse_args())
