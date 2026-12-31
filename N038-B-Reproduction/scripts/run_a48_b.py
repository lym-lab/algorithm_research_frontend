"""Paired B experiments on A48's fixed 29 train / 6 validation protocol."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[name]='1'
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from n038b.a48 import A48Adapter
from n038b.a48_data import OUT, SEEDS, require, write_json, sha
from n038b.a48_examples import load_group, message, comparisons
from n038b.models import build_model
from n038b.training import TrainingConfig, train_model

# Ablations keep the SC topology and Adam training fixed, varying activation only.
# The v1 DBN/DNN underfit sharply on the small A48 protocol (DBN stayed at
# chance). Their corrected v2 implementations keep the same payload/shape and
# training budget while adding train-only input standardization and normalizing
# the hidden signals. The legacy classes remain available as dbn/dnn v1; the
# default table names stay dbn/dnn so the report and result schema are stable.
RUNS = {**{opt:('a48',opt,'sgelu') for opt in ('adam','sgd')},
        **{m:(m + '_v2' if m in ('dbn','dnn') else m, 'adam',
               'sigmoid' if m=='dbn' else 'relu') for m in ('cnn','dcnn','dnn','dbn')},
        # Paper Table 11 uses DCNN + ReLU/Swish/sigmoid/tangent. The existing
        # dcnn run is DCNN+ReLU; these are the three additional activation
        # controls. They are separate from the A48-architecture act_* runs.
        **{'dcnn_act_'+a:('dcnn','adam',a) for a in ('swish','sigmoid','tanh')},
        **{'act_'+a:('a48','adam',a) for a in ('relu','swish','sigmoid','tanh')}}


def load_best(path):
    state = torch.load(path, map_location='cpu', weights_only=True)
    cfg = state['config']
    model = build_model(cfg['model'], activation=cfg['activation'],eta=cfg['eta'])
    model.load_state_dict(state['model_state'])
    return model.eval(),state['epoch']


def score(model,x,y,records,seed):
    from curve import decode
    from n038.metrics import bit_metrics
    start=time.perf_counter()
    with torch.inference_mode():
        pred=np.concatenate([(model(torch.from_numpy(x[i:i+32]))>=0).numpy().astype('u1')
                             for i in range(0,len(x),32)])
    elapsed=time.perf_counter()-start
    rows=[]
    for rec,target,guess in zip(records,y.reshape(-1,1024),pred.reshape(-1,1024),strict=True):
        image,expected,scalar=message(rec['id'],'validation',rec['start'],seed)
        require(np.array_equal(target,expected),'Label mismatch')
        try:
            restored=decode(guess,scalar)
            pixel_errors=int((restored!=image).sum())
        except ValueError:
            pixel_errors=None
        c=comparisons(target,guess)
        rows.append(dict(id=rec['id'],start=rec['start'],stop=rec['stop'],**c,
                         errors=c['fp']+c['fn'],pixel_errors=pixel_errors,
                         verified_export=rec['verified_export'],selection_overlap=rec['selection_overlap']))
    summary={}
    for name,keep in [('full',[True]*len(rows)),('nonoverlap',[not r['selection_overlap'] for r in rows]),
                      ('matched_files',[r['verified_export'] for r in rows])]:
        valid=np.array(keep)
        subset=[r for r,k in zip(rows,keep) if k]
        metrics=bit_metrics(y.reshape(-1,1024)[valid],pred.reshape(-1,1024)[valid])
        metrics.update(images=len(subset),errors=metrics['fp']+metrics['fn'],
                       exact_images=sum(r['pixel_errors']==0 for r in subset),
                       undecodable=sum(r['pixel_errors'] is None for r in subset))
        summary[name]=metrics
    return dict(validation=summary,segments=rows,inference_s=elapsed,ms_per_block=elapsed*1000/len(y))


def job(name,seed,threads):
    torch.set_num_threads(threads)
    model,opt,act=RUNS[name]
    adapter=A48Adapter(seed)
    train_x,train_y,meta=load_group(seed,'train')
    val_x,val_y,_=load_group(seed,'selection')
    folder=OUT/'runs'/name/f'seed{seed}'
    folder.mkdir(parents=True,exist_ok=True)
    result=folder/'report.json'
    if result.exists():
        r=json.loads(result.read_text(encoding='utf8'))
        require(r['input_id']==meta['input_id'] and r['checkpoint_sha256']==sha((folder/r['weights']).read_bytes()),
                'Run identity mismatch')
        return name,seed,'already completed'
    cfg=TrainingConfig(model=model,optimizer=opt,activation=act,loss='mse',seed=seed,
                       min_epochs=10,epochs=10,batch_size=32,learning_rate=.001,
                       data_role='A48 local paired validation, training clips 60-64s, selection 130-134s')
    loaders=[]
    for istrain,x,y in [(True,train_x,train_y),(False,val_x,val_y)]:
        loaders.append(torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(torch.from_numpy(x),torch.from_numpy(y)),batch_size=32,
            shuffle=istrain,generator=torch.Generator().manual_seed(seed+1057)))
    saved=folder/'trained.json'
    if not saved.exists():
        with redirect_stdout(io.StringIO()):
            train=train_model(*loaders,cfg,folder)
        train['checkpoint']=Path(train['checkpoint']).name
        train['input_id']=meta['input_id']
        write_json(saved,train)
    train=json.loads(saved.read_text(encoding='utf8'))
    require(train['input_id']==meta['input_id'] and train['config']==vars(cfg),'Stale training')
    path=folder/train['checkpoint']
    best,epoch=load_best(path)
    require(epoch==min(train['history'],key=lambda x:x['validation_loss'])['epoch'],'Selection mismatch')
    vx,vy,vmeta=load_group(seed,'validation')
    evaluation=score(best,vx,vy,vmeta['records'],seed)
    require(evaluation['validation']['full']['bits']==352256,'Incomplete coverage')
    report=dict(name=name,seed=seed,config=vars(cfg),input_id=meta['input_id'], weights=path.name,
                checkpoint_sha256=sha(path.read_bytes()),test_accessed=False,best_epoch=epoch,
                elapsed_train_s=train['elapsed_seconds'],peak_rss_sampled=train['sampled_peak_rss_bytes'],
                parameters=train['parameter_count'],**evaluation)
    write_json(result,report)
    return name,seed,round(train['elapsed_seconds'],2),round(report['inference_s'],2),evaluation['validation']['full']['ber']


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--runs',nargs='+',choices=RUNS,default=list(RUNS))
    p.add_argument('--seeds',type=int,nargs='+',choices=SEEDS,default=SEEDS)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--threads',type=int,default=3)
    args=p.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs=[pool.submit(job,n,s,args.threads) for n in dict.fromkeys(args.runs) for s in dict.fromkeys(args.seeds)]
        for done in as_completed(jobs):
            print(done.result(),flush=True)
