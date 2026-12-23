"""Reporting caliber for the web service (D016 / D017 / D019).

Pure data, no torch import, so the stub pipeline can carry the same wording.
This is the block every response embeds: it states what the numbers are, what
they are not, and which reading rule the reader must apply.
"""
from __future__ import annotations

CALIBER = {
    "thresholds_used": False,
    "rates_reported": False,
    "statement": (
        "本接口只报告检测器的原始连续分数，并给出同一条音频的 clean / A_only / P_only / "
        "Parallel 对照列。作者发布件的操作点在本载体上对 clean 音频同样触发（AUDIT A19.3、"
        "D016），因此这里不使用任何阈值，不输出“检出/未检出”，也不输出 TPR@1%FPR 一类比率。"
        "要恢复阈值口径必须先取得独立标定与评测集（M2b），单条音频不构成统计量。"
    ),
    "reading_rule": (
        "分数只能作为差值来读：与同一请求返回的 scores.controls 对照列一起比较；"
        "controls 与 selected 共用同一份 evaluate.py:127-137 残差构造。"
    ),
    "single_sample": "每次请求只处理一段音频，N=1，无任何统计意义。",
}

CAVEATS = {
    "audio_seal": (
        "A 残差来自作者历史发布件的 step-600 适配生成器（A_T），并按作者的复用纪律"
        "限制在官方基座残差功率以内（evaluate.py:130-131）；它不是官方基座 A，"
        "正式基准中的官方 A 与适配 A_T 是分开报告的。因此这里是“纪律后的适配 AudioSeal”，"
        "与官方 A 或未约束的原始 AudioSeal 输出均可能不同。"),
    "perth": (
        "P 列是 PerTh 隐式水印生成器自带解码器的置信度（resemble-perth 1.0.1 不提供独立检测器），"
        "属代理分数；上游 evaluate.py:93-107 用的是同一个代理量。它会被 AudioSeal 的残差抬高"
        "（AUDIT A19.4、D017），必须与 clean / A_only 对照一起读；"
        "PerTh 自带的 0.5 硬边界同样会对“只带 AudioSeal”的音频报警。"),
    "parallel_ap": (
        "论文 Eq. 1 的 α_i=1 直接叠加，不做等 SNR 重标（论文明确 “rather than equal-SNR rescaling”）。"),
    "masknet_at_p": (
        "使用历史发布 v0.2.0-latent600 的 masknet.pt；作者本人在 train_mask.py 声明该权重不是经过验证的"
        "论文 MaskNet（AUDIT A15 / U3），且在同一条 6 s 语音上两通道均值 0.99834 / 0.9999995，"
        "路由与直接叠加在数值上不可分（A20、R13）。⇒ 本方法能证明的是论文 Eq. 5 的实现成立，"
        "不是论文报告的路由收益。"),
    "patfm": (
        "本项目按论文 §III-B / Eq. 4 结构自行实现的训练无关版本；STFT 尺寸、局部信噪比斜坡、"
        "平坦度组合、rho、平滑核等 8 项常数论文未规定、全部自设（AUDIT A21.2、D019），"
        "且未做任何参数搜索。不是论文表格中的 PA-TFM 结果。"
        "power_match_to_parallel 是我方控制项，论文中不存在。"),
}


def for_method(method_id: str) -> dict:
    block = dict(CALIBER)
    block["applies_to"] = method_id
    block["method_caveat"] = CAVEATS[method_id]
    return block
