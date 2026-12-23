
import streamlit as st

from frontend_embedding import render_embedding
from frontend_extraction import render_extraction
from frontend_attacks import render_attacks
from frontend_analysis import render_analysis
from frontend_principle import render_principle

# ==========================================
# 1. 页面基础配置
# ==========================================

st.set_page_config(
    page_title="SS-TD安全音频水印平台",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# 2. 左侧导航栏
# ==========================================

with st.sidebar:

    st.title("🎵 SS-TD")

    st.caption("安全音频水印实验与验证平台")

    st.divider()

    page = st.radio(
        "功能导航",
        [
            "🏠 项目首页",
            "🔒 水印嵌入",
            "🔓 水印提取",
            "🛡️ 攻击测试",
            "📊 实验分析",
            "📚 算法原理"
        ]
    )

    st.divider()

    st.markdown("### 项目信息")

    st.write("内容保护论文复现与探索")

    st.write("SS-TD Audio Watermarking")

    st.caption("Version 1.1")


# ==========================================
# 3. 项目首页
# ==========================================

if page == "🏠 项目首页":

    st.title("SS-TD 安全音频水印实验与验证平台")

    st.markdown(
        """
        基于 GRP、XOR、Shamir 秘密共享
        和 DWT-DCT-SVD 的音频水印系统。

        本项目实现原论文核心算法的独立复现，
        并开展音频质量、嵌入容量、攻击鲁棒性、
        安全性及复现差异分析。
        """
    )

    st.divider()

    st.subheader("实验研究成果")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("SQAM音频", "20段")

    c2.metric("标准水印", "27张")

    c3.metric("R11-D无攻击恢复率", "100%")

    c4.metric("R8增益补偿恢复率", "99.75%")

    st.caption(
        "以上为此前指定实验条件下的研究结果，"
        "不代表任意音频及攻击条件下的性能保证。"
    )

    st.divider()

    st.subheader("系统主要功能")

    left, right = st.columns(2)

    with left:

        st.markdown("### 🔒 水印嵌入")

        st.write(
            "将灰度图像水印嵌入音频，"
            "输出带水印音频及辅助参数。"
        )

        st.markdown("### 🛡️ 攻击测试")

        st.write(
            "模拟常见音频信号处理攻击，"
            "评价水印恢复性能。"
        )

    with right:

        st.markdown("### 🔓 水印提取")

        st.write(
            "使用带水印音频及辅助参数，"
            "通过秘密共享机制恢复原始水印。"
        )

        st.markdown("### 📊 实验分析")

        st.write(
            "展示音质、容量、鲁棒性、"
            "安全性及扩展研究成果。"
        )

    st.divider()

    st.subheader("论文复现说明")

    st.info(
        "核心算法及无攻击恢复功能已完成验证。"
        "原论文部分SNR与鲁棒性数值尚未完全复现，"
        "ODG评价暂未完成。"
    )


# ==========================================
# 4. 水印嵌入页面
# ==========================================

elif page == "🔒 水印嵌入":

    render_embedding()


# ==========================================
# 5. 水印提取页面
# ==========================================

elif page == "🔓 水印提取":

    render_extraction()


# ==========================================
# 6. 攻击测试页面
# ==========================================

elif page == "🛡️ 攻击测试":

    render_attacks()


# ==========================================
# 7. 实验分析页面
# ==========================================

elif page == "📊 实验分析":

    render_analysis()


# ==========================================
# 8. 算法原理页面
# ==========================================

elif page == "📚 算法原理":

    render_principle()
