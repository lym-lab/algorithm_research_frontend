"""Editable plots backed by phase-four CSV. Both Chinese and English labels."""
from __future__ import annotations
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib import font_manager
import numpy as np

COLORS=("#bc693f","#637aa6","#277c72")
BLUE,ORANGE="#277c72","#bc693f"


def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def clean_axes(*axes):
    for axis in axes:
        axis.spines[["right","top"]].set_visible(False)
        axis.grid(axis="y",color="#b8c1c9",alpha=.25)
        axis.set_axisbelow(True)


def bars(axis,labels,series,translate,ymax=105,show_n=False):
    x=np.arange(len(labels))
    width=.72/len(series)
    for j,(name,values,color) in enumerate(series):
        y=[100*hits/total if total else 0 for hits,total in values]
        rectangles=axis.bar(x+(j-(len(series)-1)/2)*width,y,width,
                            label=name,color=color)
        tag=[f"{hits}/{total}" for hits,total in values] if show_n else [f"{int(round(k))}" for k in y]
        axis.bar_label(rectangles,labels=tag,padding=2,fontsize=8)
    axis.set(xticks=x,xticklabels=labels,ylim=(0,ymax),ylabel=translate("完整恢复率（%）","Complete recovery (%)"))
    axis.legend(frameon=False,fontsize=9,loc="upper center",bbox_to_anchor=(.5,1.02),ncol=len(series))


def save(fig,output):
    fig.savefig(output,dpi=160,facecolor="white")
    plt.close(fig)


def sync_plot(results,output,tr):
    trials=[r for r in read(results/"sync_trials.csv") if r["study_split"]=="heldout" and r["complete"]!=""]
    stress=[r for r in read(results/"sync_dense_stress.csv") if r["kind"]=="random_cut"]
    attacks=["crop20","crop40","crop100","crop480","random_crop","pad77","pad130"]
    annotate=[tr("裁剪20","Cut 20"),tr("裁剪40","Cut 40"),tr("裁剪100","Cut 100"),tr("裁剪480","Cut 480"),
              tr("随机裁剪","Random cut"),tr("补零77","Pad 77"),tr("补零130","Pad 130")]
    names=[tr("固定解码","Fixed"),tr("仅搜包位置","Packet only"),tr("盲同步搜索","Coarse + fine")]
    protocols=("fixed","packet_only","blind_sync")
    def count(records,key):
        selected=[r for r in records if key(r)]
        return sum(int(r["complete"]) for r in selected),len(selected)
    fig,(left,right)=plt.subplots(1,2,figsize=(13,4.8),layout="constrained",gridspec_kw={"width_ratios":[2.4,1]})
    bars(left,annotate,[(label,[count(trials,lambda r:r["method"]==name and r["attack"]==condition)
                                for condition in attacks],color)
                       for label,name,color in zip(names,protocols,COLORS)],tr,ymax=114)
    left.set(title=tr("主试验  ·  20 位说话人，8/32 位","Main test  |  20 speakers, 8/32 bits"),
             xlabel=tr("时间编辑（毫秒）","Time modification (ms)"))
    group_names=("fixed","coarse","dense_fallback")
    vals=[count(stress,lambda r:r["decoder"]==name) for name in group_names]
    x=np.arange(3)
    boxes=right.bar(x,[100*k/n for k,n in vals],color=COLORS,width=.54)
    right.bar_label(boxes,labels=[f"{k}/{n}" for k,n in vals],padding=3,fontsize=10)
    right.set(ylim=(0,103),xticks=x,xticklabels=[tr("固定","Fixed"),tr("粗细搜索","Coarse + fine"),tr("致密回退","Dense fallback")],
              title=tr("另一组语音  ·  已锁门限","Second utterances  |  Frozen threshold"))
    fig.suptitle(tr("裁剪与时移同步验证  ·  分母包含嵌入失败","Synchronization after crop and shift  |  All planned requests"))
    clean_axes(left,right)
    save(fig,output)


def learned_plot(root,output,tr):
    records=read(root/"training.csv")
    validation=read(root/"wav_validation.csv")
    ablated=read(root/"carrier_ablation.csv")
    fig,(train,test)=plt.subplots(1,2,figsize=(12,4.8),layout="constrained")
    train_rows=[r for r in records if r["parity_loss"]]
    context=[r for r in records if r["phase"]=="context"]
    for group,column,label,color in (
            (train_rows,"parity_loss",tr("奇偶 BCE（20 步移动平均）","Parity BCE (20-step mean)"),BLUE),
            (context,"joint_loss",tr("上下文交叉熵（20 步移动平均）","Context CE (20-step mean)"),ORANGE)):
        observed=np.asarray([float(r[column]) for r in group])
        step=[int(r["step"]) for r in group]
        train.plot(step[19:],np.convolve(observed,np.full(20,1/20),mode="valid"),label=label,color=color,lw=2)
    train.axvline(80,color="#b7bcc3",ls="--",lw=.8)
    train.axvline(420,color="#b7bcc3",ls="--",lw=.8)
    train.set(title=tr("CPU 训练损失","CPU training losses"),xlabel=tr("训练步数","Step"),
              ylabel=tr("各阶段各自的损失","Stage-specific loss"))
    train.legend(frameon=False,fontsize=9)
    groups=[[r for r in validation if r["cohort"]=="heldout" and r["method"]=="nearest" and r["condition"]==name]
            for name in ("clean","gaussian20")]
    groups.append([r for r in ablated if r["mode"]=="zero_carrier"])
    rates=[(sum(int(r["complete"]) for r in g),len(g)) for g in groups]
    bb=test.bar(range(3),[100*a/b for a,b in rates],color=(BLUE,BLUE,ORANGE),width=.58)
    test.bar_label(bb,labels=[f"{a}/{b}" for a,b in rates],padding=5)
    test.set(xticks=range(3),xticklabels=[tr("无失真","Clean"),tr("20 dB 噪声","20 dB noise"),tr("移除显式载波","Carrier removed")],
             title=tr("实际 WAV 回读  ·  20 位独立说话人","PCM16 reread  |  20 held-out speakers"),
             ylabel=tr("8 位完整恢复率（%）","8-bit complete recovery (%)"),ylim=(0,110))
    clean_axes(train,test)
    save(fig,output)


def matched_plot(results,output,tr):
    rows=[r for r in read(results/"matched_summary.csv") if r["subset"]=="all"]
    lookup={(r["backend"],r["condition"]):r for r in rows}
    conditions=["clean","gaussian","scale90","resample_half","resample_double","mp3_64","median3","lowpass5k","echo"]
    labels=[tr(a,b) for a,b in zip(["干净","高斯","缩放","半倍","两倍","MP3","中值","低通","回声"],
                                    ["Clean","Noise","Gain","Half SR","Double SR","MP3","Median","Lowpass","Echo"])]
    fig,(left,right)=plt.subplots(1,2,figsize=(13,4.6),layout="constrained",gridspec_kw={"width_ratios":[2.1,1]})
    def proportions(backend):
        return [(int(lookup[backend,c]["complete_count"]),int(lookup[backend,c]["attempts"])) for c in conditions]
    bars(left,labels,[("DCT-QIM",proportions("baseline"),ORANGE),
                      ("WavMark",proportions("wavmark"),BLUE)],tr,ymax=113)
    left.set(title=tr("32 位 / 一秒  ·  每条件同一批 36 个请求","32 bits / one second  |  Same 36 requests per condition"))
    control=[]
    for backend in ("baseline","wavmark"):
        x=lookup[backend,"all_marked"]
        control.append([float(x[k])*100 for k in ("complete_recovery_rate_all","conditional_complete_recovery",
                                                   "candidate_ber_coverage")])
    x=np.arange(3)
    for delta,series,color in ((-.17,control[0],ORANGE),(.17,control[1],BLUE)):
        group=right.bar(x+delta,series,.31,color=color)
        right.bar_label(group,labels=[f"{y:.1f}%" for y in series],padding=3,fontsize=8)
    right.set(xticks=x,xticklabels=[tr("全部请求","All requests"),tr("成功嵌入后","After embed"),tr("候选覆盖率","Candidate coverage")],
              ylim=(0,111),ylabel="%",title=tr("九个标记条件合计","Across nine marked conditions"))
    clean_axes(left,right)
    save(fig,output)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--docs",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--lang",choices=("zh","en"),default="zh")
    p.add_argument("--font-file",type=Path)
    a=p.parse_args()
    if a.lang=="zh":
        if a.font_file:
            font_manager.fontManager.addfont(a.font_file)
            plt.rcParams["font.family"]=font_manager.FontProperties(fname=a.font_file).get_name()
        else:
            fonts={entry.name for entry in font_manager.fontManager.ttflist}
            family=next((n for n in ("Noto Sans CJK SC","Microsoft YaHei","PingFang SC","Noto Sans CJK JP") if n in fonts),None)
            if family is None:
                p.error("Install a CJK font, supply --font-file, or select --lang en.")
            plt.rcParams["font.family"]=family
    plt.rcParams["axes.unicode_minus"]=False
    a.output.mkdir(parents=True,exist_ok=True)
    tr=lambda zh,en: zh if a.lang=="zh" else en
    sync_plot(a.docs/"results",a.output/"sync_recovery.png",tr)
    learned_plot(a.docs/"research",a.output/"learned_recovery.png",tr)
    matched_plot(a.docs/"results",a.output/"matched_comparison.png",tr)

if __name__=="__main__":
    main()
