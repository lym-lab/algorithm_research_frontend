"""Render the frozen Stage 7 matched comparison from the delivered result CSV."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

root=Path.cwd()
out=root/"stage7-delivery"
font=root/"input_sources/NotoSansCJK-Regular.otf"
if font.exists():
    font_manager.fontManager.addfont(str(font))
    plt.rcParams["font.family"]=font_manager.FontProperties(fname=str(font)).get_name()
    chinese=True
else:
    chinese=False
with (out/"STAGE7_FINAL_RESULTS.csv").open(encoding="utf-8-sig") as f:
    rows=[r for r in csv.DictReader(f) if r["protocol"]=="matched_12speakers_1s_32b" and r["subset"]=="all"]
method_names=["DiscreteWM Lite A fixed","DiscreteWM Lite A localized","DCT-QIM B","WavMark official low-level"]
labels=["A · fixed","A · localized","DCT-QIM B*","WavMark"]
palette=["#2556A0","#46A4A0","#B77B25","#65738E"]
conditions=["clean","gaussian","scale90","mp3_64"]
key={(r["method"],r["condition"]):r for r in rows}
fig,ax=plt.subplots(1,2,figsize=(11.4,4.8),sharex=True)
x=np.arange(len(conditions))
w=.187
for i,(name,label,color) in enumerate(zip(method_names,labels,palette,strict=True)):
    for k,field in enumerate(("ber","complete_rate")):
        y=[float(key[name,c][field])*100 for c in conditions]
        offset=x+(i-1.5)*w
        ax[k].bar(offset,y,w*.92,color=color,label=label,zorder=3)
        for u,v in zip(offset,y,strict=True):
            if v==0:
                ax[k].plot(u,0,"o",color=color,ms=3,clip_on=False,zorder=5)
for chart,limit in zip(ax,(56,106),strict=True):
    chart.set_ylim(0,limit)
    chart.set_xticks(x, ["无攻击","高斯","0.9 增益","MP3 64k"] if chinese else ["Clean","Gaussian","Gain 0.9","MP3 64k"])
    chart.grid(axis="y",alpha=.24,zorder=0)
    chart.spines[["top","right"]].set_visible(False)
    chart.set_ylabel("%")
ax[0].set_title("候选位误码率" if chinese else "Candidate BER",loc="left",fontweight="bold")
ax[1].set_title("完整恢复率（按计划请求）" if chinese else "Exact recovery (all scheduled requests)",loc="left",fontweight="bold")
fig.suptitle("冻结配对评测 · 1 秒、32 位、12 人" if chinese else "Frozen matched evaluation · 1 second, 32 bits, 12 speakers",
             x=.07,y=.966,ha="left",fontweight="bold",fontsize=16)
handles,_=ax[0].get_legend_handles_labels()
fig.legend(handles,labels,loc="upper left",bbox_to_anchor=(.06,.915),ncol=4,frameon=False)
foot=("* DCT-QIM 的 BER 覆盖率为 33.33%，其他方法为 100%。每方法每条件 36 个计划请求。零值以圆点表示。"
      if chinese else "* DCT-QIM BER coverage is 33.33%; other methods have 100%. 36 attempts per method and condition. Dots denote zero.")
fig.text(.07,.043,foot,fontsize=9,color="#3D4655")
fig.subplots_adjust(top=.77,bottom=.18,left=.075,right=.97,wspace=.26)
fig.savefig(out/"STAGE7_MATCHED_COMPARISON.png",dpi=180,facecolor="white")
