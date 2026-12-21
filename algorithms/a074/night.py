"""Local overnight run. Repeating the same command resumes the latest checkpoint."""
import argparse
from datetime import datetime, timedelta
import hashlib
import json
import os
from pathlib import Path
import random
import time
import torch
from train import update, validate
from model import Watermark
from audio_data import files, read, segment, message, metrics

BASE = Path(__file__).resolve().parent
ROOT = BASE/"data/fma2200"
OUT = BASE/"runs/night_2000"
PILOT = BASE/"runs/pilot_20261215_002745/best.pt"


def save(path, value):
    tmp = path.with_suffix(path.suffix+".tmp")
    if path.suffix == ".pt":
        torch.save(value,tmp)
    else:
        tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding="utf8")
    for i in range(6):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if i==5:
                raise
            time.sleep(.2)


def write_report(out, row):
    history=out/"validation.jsonl"
    label={"running":"训练中","completed":"已完成","validating":"正在验证","paused":"已暂停"}[row["state"]]
    content=["# A074 夜间训练进度", "",
             f"**{label}**　{row['step']:,} / {row['total']:,} 步（{100*row['step']/row['total']:.1f}%）",
             "",f"记录时间 {row['updated'].replace('T',' ')}，进程号 {row['pid']}。"]
    if row["state"] in ("running","validating") and row["step"]>=100:
        content+=["",f"预计结束于 {row['eta'].replace('T',' ')}。估算会随速度和验证耗时而变化。"]
    content+=["","这是最近一次写入的记录。重新打开可查看更新。若长时间没有更新，请查看 status.json 与 stderr.log。",
              "", "## 验证集结果", "",
              "每 2000 步评估 100 首固定曲目，按逐位准确率保存最佳模型。独立测试集未参与选模。",
              "", "| 轮次 | 步数 | 逐位准确率 | 100 位全部正确 | 平均 SNR |",
              "|---:|---:|---:|---:|---:|"]
    if history.exists():
        for j,line in enumerate(history.read_text(encoding="utf8").splitlines(),1):
            v=json.loads(line)
            content.append(f"| {j} | {v['step']} | {v['acc_pct']:.2f}% | {v['exact_pct']:.1f}% | {v['snr_db']:.2f} dB |")
    if row["best_step"]:
        content+=["",f"最佳权重为第 {row['best_step']} 步的 [best.pt](best.pt)。"]
    else:
        content+=["","第 1 轮结束后显示首次验证结果。"]
    text=chr(10).join(content)+chr(10)
    try:
        (out/"progress.md").write_text(text,encoding="utf8")
    except OSError:
        pass


def write_row(path,row):
    with path.open("a",encoding="utf8") as f:
        print(json.dumps(row),file=f)
    print(row,flush=True)


def now():
    return datetime.now().isoformat(timespec="seconds")


def train(root, out, initial, epochs=10, samples=500000, interval=100,
          device="cuda", limit=None):
    torch.set_num_threads(4)
    torch.manual_seed(74)
    random.seed(74)
    paths=files(root/"training")
    val=files(root/"validation")
    total=epochs*len(paths)
    config=dict(samples=samples,batch=1,seed=74,synthetic=False,data=str(root/"training"),
                validation=str(root/"validation"),epochs=epochs,steps=total,
                initial=str(initial),lr=1e-4,recompute=True,warmup=0,device=device,
                interval=len(paths),save_every=interval,
                manifest=hashlib.sha256((root/"manifest.json").read_bytes()).hexdigest())
    net=Watermark().to(device)
    opt=torch.optim.Adam([*net.encoder.parameters(),*net.decoder.parameters()],lr=config["lr"])
    adv=torch.optim.Adam(net.adversary.parameters(),lr=config["lr"])
    ck=out/"resume.pt"
    status=out/"status.json"
    step=0
    elapsed=0.
    best=-1.
    best_step=0
    pool=[]
    if ck.exists():
        state=torch.load(ck,map_location="cpu",weights_only=True)
        if state["config"]!=config:
            raise ValueError("Configuration or dataset changed")
        net.load_state_dict(state["net"])
        opt.load_state_dict(state["opt"])
        adv.load_state_dict(state["adv"])
        step=state["step"]
        best,best_step=state["best"],state["best_step"]
        pool=state["pool"]
        elapsed=state["elapsed"]
        random.setstate(state["python_rng"])
        torch.set_rng_state(state["cpu_rng"])
        if device=="cuda":
            torch.cuda.set_rng_state(state["gpu_rng"])
        for f in (out/"train.jsonl",out/"validation.jsonl"):
            if f.exists():
                records=[]
                for line in f.read_text(encoding="utf8").splitlines():
                    try:
                        if json.loads(line)["step"]<=step:
                            records.append(line+"\n")
                    except json.JSONDecodeError:
                        pass
                f.write_text("".join(records),encoding="utf8")
    else:
        net.load_state_dict(torch.load(initial,map_location="cpu",weights_only=True)["net"])
        save(out/"config.json",config)
    start=time.monotonic()
    def seconds():
        return elapsed+time.monotonic()-start

    def progress(mode):
        t=seconds()
        remaining=t*(total-step)/step if step else None
        row=dict(state=mode,pid=os.getpid(),updated=now(),step=step,total=total,
                 completed_epochs=step//len(paths),seconds=round(t,1),
                 best_validation_pct=best if best_step else None,best_step=best_step,
                 eta=(datetime.now()+timedelta(seconds=remaining)).isoformat(timespec="minutes") if remaining is not None else None)
        save(status,row)
        write_report(out,row)

    def checkpoint():
        save(ck,dict(config=config,step=step,net=net.state_dict(),opt=opt.state_dict(),
                     adv=adv.state_dict(),pool=pool,elapsed=seconds(),best=best,best_step=best_step,
                     python_rng=random.getstate(),cpu_rng=torch.get_rng_state(),
                     gpu_rng=torch.cuda.get_rng_state() if device=="cuda" else None))

    if not ck.exists():
        checkpoint()
    progress("running")
    print(now(),device,"starting at",step,"of",total,flush=True)
    net.train()
    while step<total:
        if (out/"pause.flag").exists():
            checkpoint()
            progress("paused")
            (out/"pause.flag").unlink()
            return
        if not pool:
            pool=random.sample(range(len(paths)),len(paths))
        x=segment(read(paths[pool.pop()]),samples,True).to(device)
        msg=message(1,device)
        noise=random.choice(["gaussian","reverb","bandpass"])
        losses=update(net,x,msg,opt,adv,noise,True,True)
        step+=1
        if step==1 or step%25==0 or step==total:
            with torch.no_grad():
                y=net.embed(x,msg)
                score=metrics(x,y,msg,net.extract(y))
            write_row(out/"train.jsonl",dict(step=step,noise=noise,seconds=round(seconds(),2),
                      peak_MiB=round(torch.cuda.max_memory_allocated()/2**20) if device=="cuda" else None,
                      **losses,**score))
            progress("running")
        if step%len(paths)==0:
            progress("validating")
            score=validate(net,val,samples,device,75)
            write_row(out/"validation.jsonl",dict(step=step,**score))
            weights=dict(config=config,step=step,net=net.state_dict())
            if score["acc_pct"]>best:
                best,best_step=score["acc_pct"],step
                save(out/"best.pt",weights)
            save(out/"model.pt",weights)
        if step%interval==0 or step%len(paths)==0 or step==limit or step==1:
            checkpoint()
            progress("running")
        if step==limit:
            progress("paused")
            return
    progress("completed")
    print(now(),"done",best_step,best,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--start",action="store_true")
    a=p.parse_args()
    if not a.start:
        print((OUT/"status.json").read_text(encoding="utf8") if (OUT/"status.json").exists() else "Not started")
        raise SystemExit
    import msvcrt
    OUT.mkdir(exist_ok=True,parents=True)
    lock=(OUT/"job.lock").open("a+b")
    lock.seek(0)
    msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    try:
        report=json.loads((ROOT/"checks.json").read_text(encoding="utf8"))
        assert report["splits"]=={"training":2000,"validation":100,"test":100}
        assert len(files(ROOT/"training"))==2000 and len(files(ROOT/"validation"))==100
        assert torch.cuda.is_available()
        train(ROOT,OUT,PILOT)
    except Exception as exc:
        save(OUT/"status.json",dict(state="failed",updated=now(),reason=str(exc)))
        raise
