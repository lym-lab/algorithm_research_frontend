"""Visualize matched clips without treating crops as independent recordings."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from bonus_verify import OUT,table
import json
from matplotlib import font_manager
from pathlib import Path
font=Path("C:/Windows/Fonts/msyh.ttc")
if font.exists():
    font_manager.fontManager.addfont(str(font))
    plt.rcParams["font.family"]=font_manager.FontProperties(fname=str(font)).get_name()
data=json.loads((OUT/"summary.json").read_text(encoding="utf-8"))
fig,ax=plt.subplots(1,2,figsize=(12,5.2))
fig.subplots_adjust(top=.74,bottom=.24,left=.07,right=.98,wspace=.22)
fig.text(.055,.905,"语音恢复实验  /  容量与转写一致性",fontsize=19,weight="bold",color="#132f43")
fig.text(.055,.837,"LibriSpeech   ·   24 位说话人   ·   48 条真人录音   ·   每组使用相同的原话和替换词",color="#536976")
colors=["#647f96","#c96433","#4665b0","#06806c"]
for i,label in enumerate(["低位写入","低位 + 预测","FLAC","FLAC + 预测"]):
    values=[data["fits_raw_pred_flac_optimized"][str(k)][i] for k in (500,1000,2000,0)]
    ax[0].bar_label(ax[0].bar(np.arange(4)+(i-1.5)*.215,values,.202,label=label,color=colors[i]),fontsize=9,padding=2)
ax[0].set_xticks(range(4),["0.5 秒","1 秒","2 秒","完整录音"])
ax[0].set_title("每侧保留时长上限与符合容量预算的条数",loc="left",fontsize=12,pad=13)
for i,label in enumerate(["原音重跑","低位恢复","无损恢复"]):
    values=[data[m][["repeat","bounded","flac"][i]]["changed"] for m in ["wav2vec2","vosk"]]
    ax[1].bar_label(ax[1].bar(np.arange(2)+(i-1)*.24,values,.215,label=label,color=colors[[0,1,3][i]]),padding=3)
ax[1].set_xticks([0,1],["Wav2Vec2 (INT8)","Vosk"])
ax[1].set_title("与原音转写不同的条数  /  完整录音",loc="left",fontsize=12,pad=13)
for a in ax:
    a.set_ylim(0,54)
    a.set_yticks([0,12,24,36,48])
    a.spines[:].set_visible(False)
    a.set_axisbelow(True)
    a.grid(axis="y",color="#dbe4eb")
    a.tick_params(length=0,pad=6)
    a.legend(loc="upper center",bbox_to_anchor=(.5,-.12),ncol=4,frameon=False,fontsize=9,columnspacing=1,handlelength=1)
fig.text(.055,.043,"预算以替换后的公开 WAV 大小为准。低位方案最多写入 4 位，允许微小误差。FLAC 保留恢复数据块时可逐字节还原。",fontsize=9,color="#536976")
fig.savefig(OUT/"comparison.png",dpi=145)
