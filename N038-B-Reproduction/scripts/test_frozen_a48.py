"""Separate full-recording test evaluation. No updates to models, positions or thresholds."""
from run_a48_b import (RUNS, load_best, OUT, SEEDS, A48Adapter, torch, np, sha, require,
                       write_json, json, ProcessPoolExecutor, as_completed, argparse)
from n038b.a48_data import CACHE, intervals
from n038b.a48_eval import inventory, full_audio
from n038b.a48_examples import message, comparisons, input_id
from n038b.baselines import a48_rate as wm
from summarize_a48_b import aggregate, table, summarize, ttest_rel, reference_for, CLASSIFICATION_METRICS

DEST=OUT/'test'


def freeze():
    lock={}
    for seed in SEEDS:
        adapter=A48Adapter(seed)
        data=json.loads((OUT/'data_verified.json').read_text(encoding='utf8'))
        identity=input_id(data['inputs'],adapter)
        group={'a_local':adapter.row['weight_sha256']}
        for name in RUNS:
            folder=OUT/'runs'/name/f'seed{seed}'
            fit=json.loads((folder/'report.json').read_text(encoding='utf8'))
            weights=folder/fit['weights']
            require(fit['name']==name and fit['seed']==seed and not fit['test_accessed']
                    and fit['input_id']==identity and fit['checkpoint_sha256']==sha(weights.read_bytes()),
                    'Invalid checkpoint')
            group[name]=dict(path=str(weights.relative_to(OUT).as_posix()),sha256=fit['checkpoint_sha256'])
        lock[str(seed)]=group
    path=DEST/'frozen.json'
    spec=dict(protocol='all intervals, test payloads, clean PCM16, threshold 0.5, v1',
              previous_B_development_exposure=True,traditional=wm.VERSION,weights=lock,
              recordings={f['sample_id']:f['prepared_sha256'] for f in inventory() if f['split']=='test'})
    if path.exists():
        require(json.loads(path.read_text(encoding='utf8'))==spec,'Test protocol changed')
    else:
        write_json(path,spec)
    return sha(path.read_bytes())


def evaluate(seed,identity):
    torch.set_num_threads(1)
    path=DEST/f'seed{seed}.json'
    if path.exists():
        data=json.loads(path.read_text(encoding='utf8'))
        require(data['identity']==identity and data['seed']==seed,'Stale test data')
        return data['rows']
    lock=json.loads((DEST/'frozen.json').read_text(encoding='utf8'))['weights'][str(seed)]
    adapter=A48Adapter(seed)
    from curve import decode
    models={}
    for name in RUNS:
        checkpoint=OUT/lock[name]['path']
        require(sha(checkpoint.read_bytes())==lock[name]['sha256'],'Changed model')
        model,_=load_best(checkpoint)
        if name in ('cnn','dcnn'):
            model.to(memory_format=torch.channels_last)
        models[name]=model
    rows=[]
    with torch.inference_mode():
        for rec in inventory():
            if rec['split']!='test':
                continue
            wave=full_audio(rec)
            sid=rec['sample_id']
            for start,stop in intervals(len(wave)):
                image,bits,key=message(sid,'test',start,seed)
                source=wave[start:stop]
                pcm,public=adapter.embed(source,bits)
                x=adapter.make_blocks(pcm,public)
                pred={'a_local':(adapter.api.predict(x,adapter.weights).ravel()>=.5).astype('u1')}
                for name,model in models.items():
                    logits=model(torch.from_numpy(x)).numpy().ravel()
                    require(logits.shape==(1024,) and np.isfinite(logits).all(),'Bad logits')
                    pred[name]=(logits>=0).astype('u1')
                for name in wm.METHODS:
                    pred[name]=wm.extract(wm.embed(source/32768.,bits,name,seed),name,seed)
                metrics={}
                for name,guess in pred.items():
                    try:
                        errors=int((decode(guess,key)!=image).sum())
                    except ValueError:
                        errors=None
                    metrics[name]=dict(**comparisons(bits,guess),pixel_errors=errors)
                rows.append(dict(id=sid,start=start,stop=stop,target=sha(bits.tobytes()),metrics=metrics))
            print(seed,sid,len(rows),flush=True)
    write_json(path,dict(seed=seed,identity=identity,rows=rows))
    return rows


def main(workers):
    identity=freeze()
    expected=[(f['sample_id'],a,b) for f in inventory() if f['split']=='test' for a,b in intervals(f['frames'])]
    results=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs={pool.submit(evaluate,s,identity):s for s in SEEDS}
        for future in as_completed(jobs):
            rows=future.result()
            require([(r['id'],r['start'],r['stop']) for r in rows]==expected,'Wrong test intervals')
            for name in ('a_local',*RUNS,*wm.METHODS):
                results.append(dict(name=name,seed=jobs[future],**aggregate([r['metrics'][name] for r in rows])))
    results.sort(key=lambda r:(r['name'],r['seed']))
    table(DEST/'by_seed.csv',results)
    summary=[]
    for name in ('a_local',*RUNS,*wm.METHODS):
        group=[r for r in results if r['name']==name]
        ref=reference_for(name)
        a=np.array([r['ber'] for r in group])
        b=np.array([r['ber'] for r in results if r['name']==ref])
        stats=summarize(a.tolist())
        row=dict(name=name,seeds=len(a),ber=stats['mean'],sd=stats['std'],
                 ci95_lo=stats['ci_low'],ci95_hi=stats['ci_high'],reference=ref,
                 paired_p=float(ttest_rel(a,b).pvalue) if np.ptp(a-b)>0 else None,
                 **{key:sum(r[key] for r in group) for key in ('bits','errors','n','exact_images','undecodable')},
                 **{key:np.mean([r[key] for r in group]) for key in ('accuracy','precision','recall','f1')})
        for metric in CLASSIFICATION_METRICS:
            values=[r[metric] for r in group]
            metric_stat=summarize(values)
            row[metric+'_mean']=metric_stat['mean']
            row[metric+'_sd']=metric_stat['std']
        summary.append(row)
    table(DEST/'summary.csv',summary)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=4)
    main(parser.parse_args().workers)
