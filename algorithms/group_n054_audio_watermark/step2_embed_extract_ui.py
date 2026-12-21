import os
import shutil
import uuid

# ffmpeg/ffprobe 兜底：非 WAV 音频（mp3/m4a 等）解码依赖系统 ffmpeg。
# 若 PATH 中未找到，则尝试常见安装位置。请放在 import librosa 之前。
_FFMPEG_CANDIDATES = [
    r"C:/ffmpeg/bin",
    r"C:/Program Files/ffmpeg/bin",
]
if shutil.which("ffmpeg") is None:
    for _d in _FFMPEG_CANDIDATES:
        if os.path.isfile(os.path.join(_d, "ffmpeg.exe")):
            os.environ["PATH"] = _d + os.pathsep + os.environ.get("PATH", "")
            break

try:
    from starlette.responses import FileResponse as _FileResponseBase
    import starlette.responses as _sr_mod
    
    class _NoContentLengthFileResponse(_FileResponseBase):
        def set_stat_headers(self, stat_result):
            super().set_stat_headers(stat_result)
            # 修正：使用 del 关键字来删除字典/Header 里的键
            if "content-length" in self.headers:
                del self.headers["content-length"]
            # 强制使用分块传输编码 (chunked)，这样 h11 就不会去校验内容长度了
            self.headers["transfer-encoding"] = "chunked" 
    
    _sr_mod.FileResponse = _NoContentLengthFileResponse
    
    import gradio.route_utils as _ru_mod
    _ru_mod.FileResponse = _NoContentLengthFileResponse
    import gradio.routes as _rt_mod
    _rt_mod.FileResponse = _NoContentLengthFileResponse
except Exception as e:
    print(f"补丁加载失败: {e}")

import os
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"


import numpy as np
import librosa
import pywt
import scipy.fftpack
import scipy.signal  # 显式导入: 否则 scipy 懒加载在部分环境下极慢(曾导致水印生成卡死)
from skimage.util import view_as_blocks
import soundfile as sf
import gradio as gr

# ==========================================
# 论文参数
# ==========================================
FRAME_LEN = 8192
DELTA = 0.05  # 论文原参数
WAVELET = 'db4' # 提升频域局部化特性的改进

# 水印生成模块 (论文 2.1)
# 两种特征模式:
#   legacy  = 原实现(Mel功率谱再平方, 固定zigzag前5系数)
#   paper   = 论文公式(1)(2)(3): gammatone谱 -> lg -> 平方归一化 -> 能量直方图

# 音频加载:
#   - soundfile 的 libsndfile 无法解码 m4a/mp3 等封装格式(报 Format not recognised);
#   - librosa.load 对这些格式会走 audioread 启动 ffmpeg 子进程, 在受限/沙箱环境下常 hang;
#   因此对非 WAV 格式先用 ffmpeg 子进程解码到临时 WAV(快且稳定), 再用 soundfile 读取,
#   最后按需 resample。WAV 直接 soundfile 读取。
_DECODED_WAV = {}
def _decode_with_ffmpeg(path, target_sr):
    import subprocess, tempfile
    fd, wav = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    args = ["ffmpeg", "-y", "-loglevel", "error", "-i", path, "-ac", "1", "-ar", str(target_sr)]
    args += [wav] if target_sr else [wav]
    subprocess.run(args, check=True, capture_output=True)
    return wav

def _load_audio(path, sr):
    p = str(path)
    if p.lower().endswith(".wav"):
        y, native = sf.read(p, dtype="float32", always_2d=False)
    else:
        target = sr if sr is not None else 44100
        key = (p, target)
        if key not in _DECODED_WAV:
            _DECODED_WAV[key] = _decode_with_ffmpeg(p, target)
        y, native = sf.read(_DECODED_WAV[key], dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr is not None and native != sr:
        y = librosa.resample(y, orig_sr=native, target_sr=sr)
    return y.astype(np.float32), (sr if sr is not None else native)

ZIGZAG_ORDER = np.array([
    [0, 1, 5, 6, 14, 15, 27, 28],[2, 4, 7, 13, 16, 26, 29, 42],
    [3, 8, 12, 17, 25, 30, 41, 43],[9, 11, 18, 24, 31, 40, 44, 53],
    [10, 19, 23, 32, 39, 45, 52, 54],[20, 22, 33, 38, 46, 51, 55, 60],
    [21, 34, 37, 47, 50, 56, 59, 61],[35, 36, 48, 49, 57, 58, 62, 63]
])

# gammatone 滤波器组缓存 (64 通道, GSL 中心频率, 论文公式1)
_GT_CACHE = {}

def gammatone_filters(sr=16000, n_filters=64, f_min=50.0, f_max=8000.0):
    """GSL 中心频率 + gammatone 冲激响应, 返回 (filters, fcs)。

    中心频率公式 (原代码指数方向写反, 已修正):
      fc_k = f_min + (f_max - f_min) * ((4.37*B_1 - 1) / (4.37*B_k - 1)) ** 0.693
      其中 B_k = 1 + 2.02 * k,  k = 0.5, 1.5, ..., n-0.5  (共 n 个内部点)
    修正前基 = (4.37*B_k-1)/(4.37*B_1-1) 单调递增, fc 从 50Hz 一路涨到 >112kHz
    (超出 Nyquist), 全部滤波器中心频率错位, 导致 watermark 提取 BER 极高。
    修正后 fc 单调从 ~456Hz 到 ~7950Hz, 覆盖 64 个 gammatone 通道。
    注: 50-450Hz 低频无通道覆盖, 属 GSL 近似公式固有盲区, 论文未讨论。
    """
    key = (sr, n_filters)
    if key in _GT_CACHE:
        return _GT_CACHE[key]
    # f_max 取 7950Hz (安全上限, 远离 Nyquist=8000Hz)
    f_max_safe = min(f_max, sr / 2 - 50)
    # GSL 内部点 k = 0.5, 1.5, ..., n-0.5
    k = np.linspace(0.5, n_filters - 0.5, n_filters)
    B = 1 + 2.02 * k
    fcs = f_min + (f_max_safe - f_min) * ((4.37 * B[0] - 1) / (4.37 * B - 1)) ** 0.693
    fcs = np.sort(fcs)  # 低->高排列
    T = 1.0 / sr
    # 每个通道的带宽 (Hz) 由 Erbs 域 +/-1 换算
    def erbs(f): return 213.36 * np.log10(1 + 4.37e-3 * f)
    def hz(e): return (10 ** (e / 213.36) - 1) / 4.37e-3
    BW = np.array([hz(erbs(fc) + 1.01) - hz(erbs(fc) - 1.01) for fc in fcs])
    n_tap = 300
    n = np.arange(n_tap)
    # gammatone 冲激响应 (Gafni/Slaney 4阶, 与 scipy.signal.gammatone 'iir' 同族)
    filters = np.zeros((len(fcs), n_tap))
    for i, (fc, bw) in enumerate(zip(fcs, BW)):
        filters[i] = (1 + 6.33224 * bw * n * T) * np.exp(-6.33224 * bw * n * T) * np.cos(2 * np.pi * fc * n * T)
    _GT_CACHE[key] = (filters, fcs)
    return filters, fcs

def multi_band_power_distribution(y, sr, n_filters=64, B=64, feature="paper"):
    """计算多频带功率分布 M(f, b)。
    feature='paper':  论文公式(1)(2)(3), gammatone -> lg -> 平方归一化 -> 直方图
    feature='legacy': 原实现, Mel功率谱再平方归一化 -> 直方图
    """
    if feature == "legacy":
        S_g = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_filters, fmax=8000)
        S_g_sq = S_g ** 2
    else:
        filters, _ = gammatone_filters(sr=sr, n_filters=n_filters)
        # 论文公式(1): S_g(f,t) = lg|S_f(t)|, 对滤波后信号按帧(512点/50%重叠)取功率再取log10
        frame_len, hop = 1024, 512
        # 向量化: (64,300)x(1,80000) 批量卷积, 再 (64,79700) -> (64,155,512) 分帧
        sig = scipy.signal.fftconvolve(y[None, :], filters, mode="valid")
        n_full = sig.shape[1] // hop * hop
        frames = sig[:, :n_full].reshape(n_filters, -1, hop)
        power = np.mean(frames ** 2, axis=2)
        S_g = np.log10(power + 1e-10)
        S_g_sq = S_g ** 2  # 论文公式(2)中的 S_g^2 (对数能量的平方)
    G = S_g_sq / (np.max(S_g_sq, axis=1, keepdims=True) + 1e-10)

    M = np.zeros((n_filters, B))
    for f in range(n_filters):
        hist, _ = np.histogram(G[f, :], bins=B, range=(0, 1))
        M[f, :] = hist / len(G[f, :])
    return M

def get_top5(dct_block, selection="zigzag"):
    """selection='zigzag': 固定zigzag顺序前5 (原实现/论文一解读)
       selection='abs':    按系数幅值取top5 (论文另一解读: main coefficients)"""
    if selection == "zigzag":
        return dct_block.flatten()[ZIGZAG_ORDER.flatten()[:5]]
    flat = dct_block.flatten()
    idx = np.argsort(-np.abs(flat))[:5]
    return flat[idx]

def generate_watermark(speech_path, B=64, feature="paper", topk="zigzag"):
    y, sr = _load_audio(speech_path, 16000)
    M = multi_band_power_distribution(y, sr, n_filters=64, B=B, feature=feature)
    blocks = view_as_blocks(M, block_shape=(8, 8))
    C = []
    for i in range(blocks.shape[0]):
        for j in range(blocks.shape[1]):
            block = blocks[i, j]
            dct_block = scipy.fftpack.dct(scipy.fftpack.dct(block.T, norm='ortho').T, norm='ortho')
            top5 = get_top5(dct_block, topk)
            C.append(np.mean(top5))

    W = [1 if C[n] > C[n-1] else 0 for n in range(1, len(C))]
    return np.array(W)

# 水印嵌入 (论文 2.2)
# MODE:
#   improved = 原实现: db4 + 水印平铺重复嵌入 + (提取端多数表决)
#   paper    = 论文:   db1 + 每位只嵌一帧(前N帧) + (提取端逐帧判决)
# 边界模式 periodization: 使"全信号一次两级DWT"与"逐帧2级DWT"逐位等价(已数值验证),
# 从而可用向量化加速; 逐帧实现(legacy)保留在 embed_watermark_legacy 中备查。
EMBED_MODE = "improved"

def _qim_target(sigma, w_n, delta):
    """公式(7)(8): 把范数量化到奇(位1)/偶(位0)格中心。向量化版。
    目标格中心 = (k+0.5)*delta, 其中 k%2 对应位 (位1->奇, 位0->偶)。
    选最近的目标格中心; 同格则不动, 否则移到相邻目标格(取更近的)。"""
    k = np.floor(sigma / delta).astype(np.int64)
    target_parity = (np.asarray(w_n) == 1).astype(np.int64)  # 位1->奇(1), 位0->偶(0)
    same = (k % 2) == target_parity
    center_same = (k + 0.5) * delta
    center_plus = (k + 1 + 0.5) * delta
    center_minus = (k - 1 + 0.5) * delta
    center_nbr = np.where(np.abs(sigma - center_plus) <= np.abs(sigma - center_minus),
                          center_plus, center_minus)
    return np.where(same, center_same, center_nbr)

def embed_watermark(music_path, speech_path, out_path=None,
                    mode=None, wavelet=None, B=64, feature="paper", topk="zigzag"):
    if out_path is None:#加随机后缀，避免覆盖
        out_path = f"watermarked_music_{uuid.uuid4().hex[:8]}.flac"
    mode = mode or EMBED_MODE
    wl = wavelet or (WAVELET if mode == "improved" else "db1")
    W_raw = generate_watermark(speech_path, B=B, feature=feature, topk=topk)
    y, sr = _load_audio(music_path, None)
    num_frames = len(y) // FRAME_LEN
    if mode == "improved":
        W = np.resize(W_raw, num_frames)          # 平铺重复(改进项), 全部帧承载水印
        n_carry = num_frames
    else:
        # 论文: 不平铺, 仅前 len(W_raw) 帧承载水印, 其余帧原样保留(不改)
        W = W_raw
        n_carry = min(len(W_raw), num_frames)

    seg = y[:n_carry * FRAME_LEN]
    X = seg.reshape(n_carry, FRAME_LEN)
    # 逐帧 2 级 DWT (periodization 边界, 与全信号一次两级DWT等价)
    a1, dE0 = pywt.dwt(X, wl, axis=1, mode="periodization")
    aE2, dE1 = pywt.dwt(a1, wl, axis=1, mode="periodization")
    sigma = np.linalg.norm(aE2, axis=1)
    sigma_prime = _qim_target(sigma, W, DELTA)
    scale = sigma_prime / (sigma + 1e-10)
    aE2m = aE2 * scale[:, None]
    a1m = pywt.idwt(aE2m, dE1, wl, axis=1, mode="periodization")
    seg_wm = pywt.idwt(a1m, dE0, wl, axis=1, mode="periodization")
    watermarked_y = np.concatenate([seg_wm.reshape(-1), y[n_carry * FRAME_LEN:]])

    watermarked_y = np.clip(watermarked_y, -1.0, 1.0).astype(np.float32)
    sf.write(out_path, watermarked_y, sr, format="FLAC")

    noise = y - watermarked_y
    snr = 10 * np.log10(np.sum(y**2) / (np.sum(noise**2) + 1e-10))
    return out_path, snr

def embed_watermark_legacy(music_path, speech_path, out_path="watermarked_music.flac"):
    """原逐帧实现(默认 symmetric 边界), 行为与改动前一致, 用于对照。"""
    W_raw = generate_watermark(speech_path)
    y, sr = librosa.load(music_path, sr=None)
    num_frames = len(y) // FRAME_LEN
    W = np.resize(W_raw, num_frames)
    watermarked_y = np.zeros_like(y)

    for n in range(num_frames):
        frame = y[n * FRAME_LEN : (n + 1) * FRAME_LEN]
        coeffs = pywt.wavedec(frame, WAVELET, level=2)
        aE = coeffs[0]
        sigma = np.linalg.norm(aE)

        alpha = int(sigma // DELTA)
        beta = sigma % DELTA
        w_n = W[n]

        # QIM 量化逻辑 (公式 7, 8)
        if w_n == 1:
            if alpha % 2 == 1: sigma_prime = sigma + DELTA/2 - beta
            else:
                if alpha == 0 and beta < DELTA/2: sigma_prime = sigma + DELTA/2 - beta
                elif beta > DELTA/2: sigma_prime = sigma + DELTA + DELTA/2 - beta
                else: sigma_prime = sigma - DELTA + DELTA/2 - beta
        else:
            if alpha % 2 == 0: sigma_prime = sigma + DELTA/2 - beta
            else:
                if alpha == 0 and beta < DELTA/2: sigma_prime = sigma + DELTA/2 - beta
                elif beta > DELTA/2: sigma_prime = sigma + DELTA + DELTA/2 - beta
                else: sigma_prime = sigma - DELTA + DELTA/2 - beta

        aE_prime = sigma_prime * (aE / (sigma + 1e-10))
        coeffs[0] = aE_prime
        frame_wm = pywt.waverec(coeffs, WAVELET)

        if len(frame_wm) > FRAME_LEN: frame_wm = frame_wm[:FRAME_LEN]
        elif len(frame_wm) < FRAME_LEN: frame_wm = np.pad(frame_wm, (0, FRAME_LEN - len(frame_wm)), 'constant')
        watermarked_y[n * FRAME_LEN : (n + 1) * FRAME_LEN] = frame_wm

    remainder = len(y) % FRAME_LEN
    if remainder > 0: watermarked_y[-remainder:] = y[-remainder:]

    watermarked_y = np.clip(watermarked_y, -1.0, 1.0).astype(np.float32)
    sf.write(out_path, watermarked_y, sr, format="FLAC")

    noise = y - watermarked_y
    snr = 10 * np.log10(np.sum(y**2) / (np.sum(noise**2) + 1e-10))
    return out_path, snr

# 水印提取 (论文 2.3)
def extract_watermark(music_path, wavelet=None, mode=None):
    wl = wavelet or (WAVELET if (mode or EMBED_MODE) == "improved" else "db1")
    y, sr = _load_audio(music_path, None)
    num_frames = len(y) // FRAME_LEN
    seg = y[:num_frames * FRAME_LEN]
    X = seg.reshape(num_frames, FRAME_LEN)
    a1, _ = pywt.dwt(X, wl, axis=1, mode="periodization")
    aE2, _ = pywt.dwt(a1, wl, axis=1, mode="periodization")
    sigma = np.linalg.norm(aE2, axis=1)
    W_extracted = (np.floor(sigma / DELTA).astype(np.int64) % 2)
    return W_extracted

# 公共指标函数
def ber_nc(W_ext, W_orig):
    """按 W_orig 长度对齐后计算 BER / NC (improved 模式平铺时自动截断重复)。"""
    W_ext = np.asarray(W_ext)
    W_orig = np.asarray(W_orig)
    n = min(len(W_ext), len(W_orig))
    a, b = W_ext[:n].astype(float), W_orig[:n].astype(float)
    ber = np.mean(a != b)
    nc = np.sum(a * b) / (np.sqrt(np.sum(a**2)) * np.sqrt(np.sum(b**2)) + 1e-10)
    return ber, nc

# UI 函数
def process_ui(music_file, speech_file, verify_file, mode):
    if not music_file or not speech_file:
        return None, "请确保上传了音乐和语音！", None
    try:
        out_path, snr = embed_watermark(music_file, speech_file, mode=mode)

        W_embed = generate_watermark(speech_file)
        W_ext = extract_watermark(out_path, mode=mode)
        if mode == "improved":
            W_ref = np.resize(W_embed, len(W_ext))   # 平铺对齐(改进项)
        else:
            W_ref = W_embed[:len(W_ext)]             # 论文: 前 N 位
        ber_same, nc_same = ber_nc(W_ext, W_ref)

        lines = [f"✅ 嵌入成功！(mode={mode})",
                 f"【透明性】SNR: {snr:.2f} dB",
                 f"【同版本】BER: {ber_same:.4f} / NC: {nc_same:.4f}"]
        if verify_file:
            W_v = generate_watermark(verify_file)
            if mode == "improved":
                W_vr = np.resize(W_v, len(W_ext))
            else:
                W_vr = W_v[:len(W_ext)]
            ber_cross, nc_cross = ber_nc(W_ext, W_vr)
            # 两版语音水印本身的位差异(不经音乐)
            n0 = min(len(W_embed), len(W_v))
            bit_diff = np.mean(W_embed[:n0] != W_v[:n0])
            lines.append(f"【跨版本】BER: {ber_cross:.4f} / NC: {nc_cross:.4f}")
            lines.append(f"【两版水印位差异率(不经音乐)】: {bit_diff:.4f}")

        lines.append("(点击右侧下载加水印后的音频 FLAC)")
        return out_path, "\n".join(lines), None
    except Exception as e:
        import traceback
        return None, f"❌ 发生错误: {e}\n{traceback.format_exc()[-800:]}", None

def extract_verify_ui(wm_music_file, new_speech_file, mode, use_vote):
    if not wm_music_file or not new_speech_file:
        return "请上传加水印的音乐和新短语音！"
    try:
        mode = "improved" if str(mode).startswith("improved") else "paper"

        W_ext = extract_watermark(wm_music_file, mode=mode)
        W_new = generate_watermark(new_speech_file)

        if len(W_ext) == 0 or len(W_new) == 0:
            return "提取或生成的水印为空，请检查音频文件。"

        if mode == "improved" and use_vote:
            # 灵活多数表决: 按位取模归并, 不要求帧数是 63 的整数倍
            idx = np.arange(len(W_ext)) % len(W_new)
            votes = np.bincount(idx, weights=W_ext.astype(float), minlength=len(W_new))
            counts = np.bincount(idx, minlength=len(W_new))
            W_voted = (votes / np.maximum(counts, 1) > 0.5).astype(int)
            ber, nc = ber_nc(W_voted, W_new)
            align_desc = f"多数表决({len(W_ext)} 帧 → {len(W_new)} 位, 平均 {len(W_ext)/len(W_new):.1f} 次重复)"
        elif mode == "improved":
            W_ref = np.resize(W_new, len(W_ext))
            ber, nc = ber_nc(W_ext, W_ref)
            align_desc = f"平铺对齐({len(W_ext)} 位 vs 平铺后的 {len(W_new)} 位)"
        else:
            W_ref = W_new[:len(W_ext)]
            ber, nc = ber_nc(W_ext, W_ref)
            align_desc = f"论文模式前 {len(W_ext)} 位对齐"

        lines = [
            "✅ 提取与比较完成",
            f"算法模式: {mode}",
            f"提取水印长度: {len(W_ext)} 位(音乐帧数)",
            f"新语音水印长度: {len(W_new)} 位(固定 63)",
            f"对齐方式: {align_desc}",
            f"【相似度】BER: {ber:.4f}  /  NC: {nc:.4f}",
        ]
        if ber < 0.05:
            lines.append("💡 几乎完全一致, 新语音极可能是嵌入时的原语音")
        elif ber < 0.15:
            lines.append("💡 高度相似, 很可能是同一版权人的同版本录音")
        elif ber < 0.30:
            lines.append("💡 部分相似, 可能是同一版权人的不同版本录音")
        elif ber < 0.40:
            lines.append("💡 小部分相似, 疑似同一版权人的不同版本录音")
        else:
            lines.append("⚠️ 差异较大, 新语音可能不是同一版权人")
        return "\n".join(lines)
    except Exception as e:
        import traceback
        return f"❌ 错误: {e}\n{traceback.format_exc()[-800:]}"

# 前端界面（双tab）
with gr.Blocks(title="语音驱动音乐版权水印系统") as demo:
    gr.Markdown("# 🎵 基于语音多频带功率分布的音乐水印系统")

    with gr.Tabs():
        with gr.Tab("嵌入水印"):
            gr.Markdown("上传 **原创音乐** 与 **版权人语音** 生成盲水印；可选上传 **另一版本录音** 做跨版本验证。")
            with gr.Row():
                with gr.Column():
                    music_input = gr.Audio(type="filepath", label="1. 上传原创音乐")
                    speech_input = gr.Audio(type="filepath", label="2. 上传版权人语音(嵌入用)")
                    verify_input = gr.Audio(type="filepath", label="3. 上传验证用语音(可选)")
                    mode_choice = gr.Radio(
                        [("improved (db4+重复嵌入)", "improved"), ("paper (db1+单遍嵌入)", "paper")],
                        value="improved", label="算法模式")
                    btn = gr.Button("🚀 执行水印嵌入与提取验证", variant="primary")
                with gr.Column():
                    audio_output = gr.File(label="5. 下载加水印后的音乐 (FLAC)(文件24h后删除)")
                    text_output = gr.Textbox(label="6. 运行结果与指标分析", lines=8)
            btn.click(process_ui, inputs=[music_input, speech_input, verify_input, mode_choice],
                      outputs=[audio_output, text_output, gr.State()])

        with gr.Tab("提取与验证"):
            gr.Markdown("上传**已加水印的音乐**和**新短语音**，提取水印并比较相似度。")
            with gr.Row():
                with gr.Column():
                    wm_music_input = gr.Audio(type="filepath", label="1. 上传已加水印的音乐")
                    new_speech_input = gr.Audio(type="filepath", label="2. 上传新短语音")
                    mode_choice = gr.Radio(
                        [("improved (db4+重复嵌入)", "improved"), ("paper (db1+单遍嵌入)", "paper")],
                        value="improved", label="算法模式")
                    use_vote = gr.Checkbox(value=True, label="4. 使用多数表决(improved 专用)")
                    btn2 = gr.Button("🔍 提取并比较水印", variant="primary")
                with gr.Column():
                    text_output_2 = gr.Textbox(label="5. 提取与相似度结果", lines=10)
            btn2.click(extract_verify_ui,
                       inputs=[wm_music_input, new_speech_input, mode_choice, use_vote],
                       outputs=[text_output_2])

if __name__ == "__main__":
    demo.launch(show_error=True)
