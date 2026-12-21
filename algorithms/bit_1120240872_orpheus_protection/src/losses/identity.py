"""身份嵌入混淆损失(论文 §4.2, Eq.7/8/9)。"""
import torch
import torch.nn.functional as F


def identity_loss(embs_adv, embs_orig, embs_ref, lam_id: float = 1.0):
    """Eq.(7)-(9)。

    参数为按编码器对齐的嵌入列表(集成):每个元素是 E_i 的输出。
      embs_adv : [E_i(x_adv)]
      embs_orig: [E_i(x)]    原始嵌入(常量,no grad,由调用方 detach)
      embs_ref : [E_i(x_r)]  远端参考歌手嵌入(常量)

    L_untar = -Σ MSE(E(x_adv), E(x))   → 最小化时嵌入远离本人
    L_tar   = +Σ MSE(E(x_adv), E(x_r)) → 拉向参考歌手
    L_ID    = L_tar + lam_id * L_untar
    """
    assert len(embs_adv) == len(embs_orig) == len(embs_ref) and len(embs_adv) > 0
    l_untar = -sum(F.mse_loss(a, o.detach()) for a, o in zip(embs_adv, embs_orig))
    l_tar = sum(F.mse_loss(a, r.detach()) for a, r in zip(embs_adv, embs_ref))
    return l_tar + lam_id * l_untar
