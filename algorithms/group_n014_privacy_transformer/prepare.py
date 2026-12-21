import hashlib, io, time, wave, zipfile, urllib.request
from pathlib import Path
import torch
import torchaudio as ta

REV = '26eb9aaf76e81b692f806f9140c2d2777410d7a1'
WEIGHT = 'hubert_fairseq_base_ls960.pth'

def fetch(name, url):
    path = Path(name)
    if not path.exists():
        print('Downloading', url, flush=True)
        tmp = path.with_suffix('.part')
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(path)
    return path

def read_audio(raw):
    with wave.open(io.BytesIO(raw)) as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (1,2,8000)
        return torch.frombuffer(bytearray(w.readframes(w.getnframes())), dtype=torch.int16).float()/32768

@torch.no_grad()
def prepare(device):
    start = time.perf_counter()
    archive = fetch('fsdd.zip','https://codeload.github.com/Jakobovski/free-spoken-digit-dataset/zip/'+REV)
    with zipfile.ZipFile(archive) as z:
        assert z.comment.decode()==REV
        files = sorted(n for n in z.namelist() if '/recordings/' in n and n.endswith('.wav'))
        labels = [Path(n).stem.split('_') for n in files]
        speakers = sorted(set(s for d,s,i in labels))
        ids = torch.tensor([(int(d),speakers.index(s),int(i)) for d,s,i in labels])
        assert len(files)==len(ids.unique(dim=0))==3000 and len(speakers)==6
        audio = [read_audio(z.read(n)) for n in files]
    weight = fetch(WEIGHT,'https://download.pytorch.org/torchaudio/models/'+WEIGHT)
    digest = hashlib.sha256(weight.read_bytes()).hexdigest()
    if digest != '2809382725ea3b9b3d62c8e94168d7587923603cca5e05e50ed3fb65502c5b75':
        raise ValueError('Check HuBERT download: SHA256 mismatch')
    model = ta.pipelines.HUBERT_BASE.get_model(dl_kwargs={'model_dir':'.'}).eval().to(device)
    resample = ta.transforms.Resample(8000,16000)
    features = torch.empty(len(files),12,768)
    # Group similar durations to limit padding. Exclude padded frames from pooling.
    order = sorted(range(len(files)), key=lambda j: len(audio[j]))
    for i in range(0,len(order),16):
        ix = order[i:i+16]
        batch = [resample(audio[j]) for j in ix]
        length = torch.tensor(list(map(len,batch)), device=device)
        waves = torch.nn.utils.rnn.pad_sequence(batch,batch_first=True).to(device)
        layers, valid = model.extract_features(waves,length)
        mask = torch.arange(layers[0].size(1),device=device)[None,:] < valid[:,None]
        features[ix] = torch.stack([(h*mask[:,:,None]).sum(1)/valid[:,None] for h in layers],1).cpu()
        if i%320==0: print(i,len(files),flush=True)
    assert torch.isfinite(features).all()
    meta = dict(revision=REV,speakers=speakers,seconds=time.perf_counter()-start,
                weight_sha256=digest,
                torch=str(torch.__version__),audio=str(ta.__version__),device=str(device))
    torch.save((features,ids,meta),'features.tmp')
    Path('features.tmp').replace('features.pt')
    print(meta)

if __name__=='__main__':
    torch.set_num_threads(4)
    prepare('cuda' if torch.cuda.is_available() else 'cpu')
