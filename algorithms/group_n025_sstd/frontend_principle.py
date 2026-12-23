"""R12-G: read-only SS-TD algorithm explainer; toy demos are not experiments."""
from html import escape
import streamlit as st

P = 257


def _flow(items):
    """Static, responsive process cards; only authored strings are inserted."""
    cards = []
    for index, (name, desc) in enumerate(items):
        if index:
            cards.append('<span style="color:#64748b;font-size:22px;padding:0 2px" aria-hidden="true">→</span>')
        cards.append(
            '<div style="flex:1 1 135px;min-width:115px;border:1px solid #91a7bd;'
            'border-top:3px solid #2875b7;border-radius:8px;padding:12px;color:inherit;'
            'box-sizing:border-box;align-self:stretch">'
            f'<strong>{escape(name)}</strong>'
            f'<div style="font-size:0.85em;margin-top:6px;opacity:.85">{escape(desc)}</div></div>'
        )
    st.markdown('<div style="display:flex;align-items:center;flex-wrap:wrap;gap:8px;'
                'margin:8px 0 20px">' + ''.join(cards) + '</div>', unsafe_allow_html=True)


def _share_values(secret, k):
    # Public, deterministic coefficients FOR THIS TEACHING EXAMPLE ONLY.
    coefficients = [int(secret), 37, 91, 12][:k]
    return [(x, sum(c * x**i for i, c in enumerate(coefficients)) % P)
            for x in range(1, 5)]


def _recover(points):
    """Evaluate the unique interpolating polynomial at zero over GF(257)."""
    result = 0
    for xi, yi in points:
        num, den = 1, 1
        for xj, _ in points:
            if xj != xi:
                num = num * (-xj) % P
                den = den * (xi - xj) % P
        result = (result + yi * num * pow(den, -1, P)) % P
    return result


def _overview():
    st.subheader("系统总体流程")
    st.caption("按数据流展示核心步骤；这是结构示意，不运行真实音频处理。")
    st.markdown("#### 水印侧：图像预处理与份额生成")
    _flow([("灰度水印", "像素矩阵"), ("GRP + XOR", "按规则置乱与掩码"),
           ("Shamir 秘密共享", "生成 n 个门限份额")])
    st.markdown("#### 音频侧：变换域嵌入")
    _flow([("原始音频", "载体信号"), ("DWT → DCT → SVD", "构造变换域表征"),
           ("奇异值嵌入", "结合水印份额与 Alpha"),
           ("逆变换", "重构带水印音频")])
    st.info("嵌入阶段同时保留提取所需的辅助参数。带水印音频和与之匹配的辅助参数共同构成提取输入。")
    st.markdown("#### 水印提取与恢复")
    _flow([("接收音频 + 辅助参数", "必要时先做 RMS 补偿"),
           ("DWT → DCT → SVD", "恢复嵌入表征"),
           ("份额重建", "反归一化及相关逆运算"),
           ("Shamir 门限恢复", "有限域插值"),
           ("逆 XOR / GRP", "恢复灰度图像")])
    st.caption("各份额的实际生成、系数位置及矩阵尺寸以项目核心实现为准；这里不替换原算法。")


def _sharing():
    st.subheader("GRP、XOR 与 Shamir 门限")
    c1, c2, c3 = st.columns(3)
    c1.markdown("**GRP：置乱**\n\n重排像素位置，隐藏原始空间结构。")
    c2.markdown("**XOR：掩码**\n\n与相应掩码异或，改变像素值；恢复时执行对应逆操作。")
    c3.markdown("**Shamir：门限共享**\n\n在有限域中构造多项式，至少 k 个正确的不同份额可重建秘密。")
    st.latex(r"f(x)=s+a_1x+\cdots+a_{k-1}x^{k-1}\pmod{257}")
    st.latex(r"s=f(0)=\sum_{i=1}^{k}y_i\prod_{j\ne i}\frac{-x_j}{x_i-x_j}\pmod{257}")
    st.caption("GF(257) 可表示 0–255 的灰度值以及有限域元素 256；份额中的 256 本身不一定是错误。")
    st.markdown("#### 交互示例：改变门限、选择份额")
    st.info("教学用单像素示例：固定公开系数，仅演示有限域插值，不用于真实加密，不调用项目算法或写入实验 CSV。")
    left, right = st.columns(2)
    with left:
        secret = st.slider("示例秘密值", 0, 255, 123, key="r12g_secret")
    with right:
        k = st.radio("门限 k（总份额 n=4）", [2, 4], horizontal=True, key="r12g_k")
    points = _share_values(secret, k)
    cs = st.columns(4)
    for c, (x, y) in zip(cs, points):
        c.metric(f"Share {x}", str(y))
    selected = st.multiselect("选择用于恢复的份额", [1, 2, 3, 4],
                              default=[1, 2], format_func=lambda x: f"Share {x}",
                              key="r12g_selected_shares")
    if len(selected) < k:
        st.warning(f"当前选中 {len(selected)} 个份额，少于门限 {k}；不能唯一确定秘密。")
    else:
        restored = _recover([p for p in points if p[0] in selected][:k])
        st.metric("插值恢复值", str(restored))
        if restored == secret:
            st.success("示例秘密恢复一致。")
        else:
            st.error("教学示例校验不一致。")
    st.caption("熵和相邻像素相关性可以分析份额的统计特征，但不能单独证明整体系统的密码学安全性。")


def _transform():
    st.subheader("DWT–DCT–SVD 变换域嵌入")
    _flow([("DWT", "小波分解：频带表征"), ("DCT", "余弦变换：系数表征"),
           ("SVD", "矩阵分解：奇异值表征")])
    st.latex(r"A=U\Sigma V^{\mathsf T}")
    st.markdown("#### 核心嵌入与恢复关系")
    st.latex(r"S'_a=\overline{S_a}+\alpha S_w^{\mathrm{norm}}")
    st.latex(r"\widetilde{S}_w^{\mathrm{norm}}="
             r"\frac{\widetilde{S}_a-\overline{S_a}}{\alpha}")
    st.markdown(
        "- $\\overline{S_a}$：用于恢复的参考载体奇异值表征。\n"
        "- $S_w^{\\mathrm{norm}}$：水印侧归一化嵌入表征。\n"
        "- $\\alpha$：嵌入强度，必须与提取参数一致。\n"
        "- $\\widetilde{S}_a$：接收音频经相关处理得到的表征。"
    )
    st.markdown("#### 交互示例：Alpha 与恢复误差")
    st.caption("标量代数示例：参考值为 2，归一化水印分量为 0.6；误差直接加在接收表征上。并非真实 SNR 或 BER 实验。")
    a = st.select_slider("Alpha", options=[.01,.05,.1,.25,.5,1.,1.5,2.,2.5,3.],
                         value=.25, key="r12g_alpha")
    e = st.slider("接收表征误差", -.1,.1,.01,step=.005,key="r12g_error")
    embedded = 2 + a*.6
    recovered = (embedded + e - 2)/a
    l,m,r=st.columns(3)
    l.metric("嵌入后表征", f"{embedded:.4f}")
    m.metric("恢复水印分量", f"{recovered:.4f}")
    r.metric("恢复绝对误差", f"{abs(recovered-.6):.4f}")
    st.latex(r"\Delta S_w^{\mathrm{norm}}=\frac{\varepsilon}{\alpha}")
    st.caption("同一表征误差下，较小 Alpha 会放大恢复误差。增加 Alpha 也可能增加载体失真；实际折中请查看实验分析中的 SQAM Alpha 图表。")


def _gain():
    st.subheader("RMS 增益估计与补偿")
    _flow([("参考 RMS", "来自攻击前带水印音频"), ("接收 RMS", "来自接收音频"),
           ("估计全局增益", "两个 RMS 的比值"), ("浮点域补偿", "除以估计增益后提取")])
    st.latex(r"\operatorname{RMS}(x)=\sqrt{\frac{1}{N}\sum_{i=1}^{N}x_i^2}")
    st.latex(r"\widehat g=\frac{\operatorname{RMS}(y)}{\operatorname{RMS}(x_w)},"
             r"\qquad \widehat x_w=\frac{y}{\widehat g}")
    st.markdown("#### 交互示例：理想正比例增益")
    st.caption("以下为无削波、无量化、无噪声的理论示例，参考 RMS 固定为 0.17；模拟增益仅用于构造接收 RMS。")
    g=st.select_slider("模拟增益",options=[.25,.5,.8,1.,1.2,1.5],value=.8,key="r12g_gain")
    reference=.17
    received=reference*g
    estimated=received/reference
    a,b,c=st.columns(3)
    a.metric("参考 RMS",f"{reference:.6f}")
    b.metric("接收 RMS",f"{received:.6f}")
    c.metric("估计增益",f"{estimated:.6f}")
    st.success(f"理想模型补偿后 RMS：{received/estimated:.6f}。")
    st.warning("实际补偿依赖可信参考 RMS 及有效的正增益。PCM_16 削波会造成不可逆信息损失；该方法不是有损压缩、滤波或重采样的通用修复。")
    st.markdown("#### 实验边界")
    st.write("R8 指定实验中，非单位增益条件下补偿后 399/400 个样本精确恢复（99.75%）；实际削波条件仍可能有误码。")
    st.caption("请到攻击测试执行实际音频实验，到实验分析查看完整历史结果。")


def render_principle():
    st.title("📚 SS-TD 算法原理")
    st.caption("核心流程、门限共享、变换域嵌入与 RMS 补偿。示意及教学算例独立于真实算法。")
    # Radio avoids running every educational panel on each interaction.
    section = st.radio("浏览原理", ["总体流程", "秘密共享", "变换域嵌入", "RMS 增益补偿"],
                       horizontal=True, key="r12g_principle_section")
    if section == "总体流程":
        _overview()
    elif section == "秘密共享":
        _sharing()
    elif section == "变换域嵌入":
        _transform()
    else:
        _gain()
