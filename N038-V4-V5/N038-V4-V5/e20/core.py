"""Source split, paper front end, placement and neural receiving."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
from scipy.io import wavfile
from n038.relational_embedding import PC_MODE,embed,received_values
from n038.paper_frontend import analyze,correlation_svd
from n038.feature_locations import FeatureLocationSpace
from n038.optimization import search
from n038.metrics import bit_metrics,signal_metrics
from network import pack,predict
from curve import encode,decode,logo

def source_fingerprint():
    entry=Path(sys.argv[0])
    if entry.suffix=='.zip':
        return hashlib.sha256(entry.read_bytes()).hexdigest()
    root=Path(__file__).resolve().parent
    digest=hashlib.sha256()
    for path in sorted(root.rglob('*.py')):
        digest.update(path.relative_to(root).as_posix().encode()+b'\0'+path.read_bytes())
    return digest.hexdigest()

def pcm(y):
    return np.clip(np.floor(y*32768),-32768,32767)/32768.

def load(root):
    meta=root/'data/metadata'
    read=lambda p:json.loads(p.read_text(encoding='utf-8-sig'))
    p=read(meta/'partitions_v1.json')
    a=read(meta/'prepared_audio_manifest.json')
    if a['state']!='complete' or a['dataset_id']!='n038-41-50e81ab97663d2ae' or p['partition_id']!='record-group-v1-dd0fb50d7079':
        raise ValueError('Unexpected dataset or split')
    ids={k:[r['sample_id'] for r in p['records'] if r['split']==k] for k in ('train','validation','test')}
    if [len(t) for t in ids.values()]!=[29,6,6] or len(set(sum(ids.values(),[])))!=41:
        raise ValueError('Invalid recording groups')
    files={r['sample_id']:r for r in a['files']}
    allowed=set(ids['train']+ids['validation'])
    verified={}
    def open_audio(sid):
        if sid not in allowed:raise ValueError('Not train or validation')
        rec=files[sid]
        path=(root/rec['audio_path']).resolve()
        if not path.is_relative_to(root/'data'):raise ValueError('Bad source path')
        attrs=path.stat()
        identity=(attrs.st_size,attrs.st_mtime_ns)
        if verified.get(sid)!=identity:
            with path.open('rb') as handle:
                if hashlib.file_digest(handle,'sha256').hexdigest()!=rec['prepared_sha256']:
                    raise ValueError('Source changed: '+sid)
            verified[sid]=identity
        rate,data=wavfile.read(path,mmap=True)
        if rate!=16000 or data.ndim!=1 or data.dtype!=np.int16:
            raise ValueError('Expected the prepared PCM16 mono 16k file: '+sid)
        if len(data)!=rec['frames']:raise ValueError('Prepared sample count changed: '+sid)
        return data
    def read_audio(sid,start,duration):
        data=open_audio(sid)
        x=data[16000*start:16000*(start+duration)]/32768.
        if len(x)!=duration*16000:raise ValueError('Truncated audio')
        return x
    read_audio.open_audio=open_audio
    return ids,read_audio

def space(x,w,rate=32,*,window_mode='standard_flattop',hop=None,decompose=True):
    gain=.15 if w!=256 or rate!=32 else .05
    frontend=analyze(x,w,hop or w//2,decompose,.125,PC_MODE if decompose else 'none',
                     window_mode=window_mode,decompose=decompose)
    return FeatureLocationSpace(frontend,1024,rate,gain)

def send(x,bits,w,loc,*,window_mode='standard_flattop',hop=None,decompose=True,use_csvd=True):
    rate=len(loc.sites)
    padded=np.pad(bits,(0,len(loc.frame_indices)*rate-len(bits)))
    z,p=embed(x,loc.frame_indices,padded,window_length=w,hop_length=hop or w//2,relative_margin=.16,
              preferred_column=float(np.mean(loc.sites)),bits_per_frame=rate,window_mode=window_mode,
              min_gain=.05 if (w,rate)==(256,32) else .15,decompose=decompose,
              pc_mode=PC_MODE if decompose else 'none',use_csvd=use_csvd)
    return pcm(z),p

def get_input(z,p):
    frontend=received_values(z,p)[2]
    c=correlation_svd(frontend.coefficients).matrix() if p.get('use_csvd',True) else frontend.coefficients
    sites=np.asarray(p['sites'])
    rate=sites.shape[1]
    if rate==32:
        return pack(c,p['frame_indices'],sites)
    images=[]
    for offset in range(0,rate,32):
        group=sites[:,offset:offset+32]
        group=np.pad(group,((0,0),(0,32-group.shape[1])),mode='edge')
        images.append(pack(c,p['frame_indices'],group))
    return np.stack(images,axis=1).reshape(-1,128,128,1)

def select(recordings,w,pop,seed,budget=350,*,method='gfevo',rate=32,**options):
    # Fitness uses the training-only direct decoder before the CNN exists.
    # No such decoder or label is used for subsequent neural measurements.
    contexts=[(x,b,space(x,w,rate,**{k:v for k,v in options.items() if k!='use_csvd'})) for x,b in recordings]
    cache={}
    raw_ber={}
    noise={}
    nbits=len(contexts)*1024
    progress=[0]
    def objective(pos):
        progress[0]+=1
        if progress[0]%25==0:print(method.upper(),progress[0],'/',budget,flush=True)
        locs=[s.decode(pos) for _,_,s in contexts]
        key=tuple((int(loc.frame_indices[0]),int(loc.sites[0])) for loc in locs)
        if key not in cache:
            errors=0
            distortion=0.
            for (x,b,_),loc in zip(contexts,locs):
                z,p=send(x,b,w,loc,**options)
                distortion+=float(np.mean((z-x)**2))
                left,right,_=received_values(z,p)
                errors+=int(((abs(left)>=abs(right)).ravel()[:len(b)]!=b).sum())
            raw_ber[key]=errors/nbits
            noise[key]=distortion/len(contexts)
            # Break exact BER ties by MSE; no possible improvement in MSE
            # can compensate for even one extra error, since 0 <= tie < .25.
            tie=.25*noise[key]/(1.e-5+noise[key])
            cache[key]=(errors+tie)/nbits
        return cache[key]
    r=search(objective,dimensions=10,lower=-10.,upper=10.,population=pop,max_evaluations=budget,seed=seed,method=method)
    best=min(cache,key=cache.get)
    return r.position,dict(evaluations=r.evaluations,population=pop,minimum_ber=raw_ber[best],selected_mse=noise[best],
               unique_locations=len(cache),unique_scores=len(set(raw_ber.values())),
               ber_range=[min(raw_ber.values()),max(raw_ber.values())],ber_history=[int(round(s*nbits))/nbits for s in r.best_history],
               fitness_history=list(r.best_history),mse_range=[min(noise.values()),max(noise.values())],
               fitness='train-only clean coefficient BER; lower MSE for ties only; no CNN scores')

def example(x,w,pos,seed,key):
    truth=encode(logo(),key,np.random.default_rng(seed))
    z,p=send(x,truth,w,space(x,w).decode(pos))
    return get_input(z,p),truth.reshape(32,32),z,p

def input_labels(blocks, public, truth):
    frames=len(public['frame_indices'])
    rate=len(public['sites'][0])
    slots=np.full((frames,len(blocks)//frames*32),-1,dtype=np.int8)
    positions=np.flatnonzero(np.broadcast_to(np.arange(slots.shape[1])<rate,slots.shape))
    slots.flat[positions[:truth.size]]=truth.ravel()
    return slots.reshape(-1,32)

def payload_probabilities(probabilities,public,bit_count):
    rate=len(public['sites'][0])
    return probabilities.reshape(len(public['sites']),-1)[:,:rate].ravel()[:bit_count]

def evaluate(z,p,params,truth,key,*,predict_probabilities=predict):
    prob=predict_probabilities(get_input(z,p),params)
    prob=payload_probabilities(prob,p,truth.size)
    if not np.isfinite(prob).all():raise ValueError('Nonfinite logits')
    bits=(prob>=.5).astype('u1').ravel()
    stats=bit_metrics(truth.ravel(),bits)
    stats['errors']=int(np.sum(truth.ravel()!=bits))
    try:
        image=decode(bits,key)
        stats.update(image_equal=bool(np.array_equal(image,logo())),image_ber=float(np.mean(image!=logo())))
    except ValueError as err:
        stats.update(image_equal=False,image_ber=None,decode_error=str(err))
        image=None
    return stats,image
