"""分离过程破坏损失(论文 §4.1, Eq.3/5/6)。

约定:所有张量第一维为 batch;
m_*  为分离模型中间 mask(或预测矩阵),形状任意但彼此一致;
v_* / a_* 为人声/伴奏 head 的输出波形或时频表示,形状一致。
"""
import torch
import torch.nn.functional as F


def mask_misguiding_loss(m_adv, m_ref, m_orig, lam_mm: float = 1.0):
    """Eq.(3): L_MM = MSE(M_adv, M_r) - lam_mm * MSE(M_adv, M_0)。

    把受保护样本的分离 mask 拉向参考歌手 x_r 的 mask、推离原始 mask,
    诱导系统性分离错误。M_r / M_0 均为缓存常量(no grad)。
    """
    return F.mse_loss(m_adv, m_ref) - lam_mm * F.mse_loss(m_adv, m_orig)


def cross_track_loss(v_adv, a_adv, v_org, a_org, lam_ct: float = 1.0):
    """Eq.(5): 跨轨迹混淆——人声输出贴近原始伴奏、远离原始人声(反之亦然)。"""
    return (
        F.mse_loss(v_adv, a_org) - lam_ct * F.mse_loss(v_adv, v_org)
        + F.mse_loss(a_adv, v_org) - lam_ct * F.mse_loss(a_adv, a_org)
    )


def separation_loss(m_adv, m_ref, m_orig, v_adv, a_adv, v_org, a_org,
                    lam_sep: float = 1.0, lam_mm: float = 1.0, lam_ct: float = 1.0):
    """Eq.(6): L_SEP = L_MM + lam_sep * L_CT。"""
    return mask_misguiding_loss(m_adv, m_ref, m_orig, lam_mm) + lam_sep * cross_track_loss(
        v_adv, a_adv, v_org, a_org, lam_ct)
