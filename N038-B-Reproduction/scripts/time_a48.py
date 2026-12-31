"""Dedicated seed 121 timing trials in separate processes. Never used to select test models."""
from run_a48_b import RUNS, TrainingConfig, train_model, load_group, OUT, torch, json, require, write_json
from summarize_a48_b import table
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
import io
import tempfile

def trial(name):
    torch.set_num_threads(1)
    seed=121
    model,opt,act=RUNS[name]
    cfg=TrainingConfig(model=model,optimizer=opt,activation=act,loss='mse',seed=seed,
                       min_epochs=100,epochs=100,data_role='timing only, 1 CPU thread, parallel load')
    folder=OUT/'timing'
    folder.mkdir(exist_ok=True)
    dest=folder/(name+'.json')
    loaders=[]
    for group in ['train','selection']:
        x,y,meta=load_group(seed,group)
        loaders.append(torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(torch.from_numpy(x),torch.from_numpy(y)),batch_size=32,
            shuffle=group=='train',generator=torch.Generator().manual_seed(seed+1057)))
    if dest.exists():
        run=json.loads(dest.read_text(encoding='utf8'))
        require(run['config']==vars(cfg) and run['input_id']==meta['input_id'],'Wrong timing run')
    else:
        with tempfile.TemporaryDirectory(dir=folder) as tmp, redirect_stdout(io.StringIO()):
            run=train_model(*loaders,cfg,tmp)
        run.pop('checkpoint')
        run['input_id']=meta['input_id']
        write_json(dest,run)
    require(len(run['history'])==100,'Timing stopped early')
    print(name,run['elapsed_seconds'],flush=True)
    return [dict(name=name,seed=seed,**r) for r in run['history'] if r['epoch']%10==0]

if __name__=='__main__':
    names=['cnn','dcnn','adam','sgd','dnn','dbn']
    with ProcessPoolExecutor(max_workers=len(names),max_tasks_per_child=1) as pool:
        rows=[row for result in pool.map(trial,names) for row in result]
    table(OUT/'timing.csv',rows)
