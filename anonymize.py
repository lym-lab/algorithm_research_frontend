# -*- coding: utf-8 -*-
"""语音匿名化核心模块（公开替代方案版）。

复现论文 "Distinguishable Speaker Anonymization Based on Formant and
Fundamental Frequency Scaling" 的核心匿名化策略：

    PRAAT 提取 Formant/F0 -> 按 alpha 缩放 -> 公开声码器重建语音

说明：
- 声学模型和声码器使用公开替代品，Formant/F0 缩放策略为核心复现内容。
- 主重建方案为 pyworld（WORLD）；pyworld 不可用时自动回退 librosa。
  librosa 回退是整体音高搬移的近似路径，结果应明确标记，不与 WORLD 混淆。
"""

import os


# numba 的文件缓存默认放在系统临时目录；在沙箱或只读临时目录的环境中，
# 创建缓存文件会卡住。这里把缓存目录默认指到进程工作目录下的 .numba_cache
# （已被 .gitignore 忽略），可用环境变量 NUMBA_CACHE_DIR 覆盖。
os.environ.setdefault(
    "NUMBA_CACHE_DIR",
    os.path.join(os.getcwd(), ".numba_cache"),
)

import numpy as np
import parselmouth
import librosa
import soundfile as sf


# 按性别设定的基频提取范围（Hz）
_PITCH_RANGE = {
    "male": (75.0, 300.0),
    "female": (100.0, 500.0),
}


# 按性别设定的共振峰提取上限频率（Hz）
_MAX_FORMANT = {
    "male": 5000.0,
    "female": 5500.0,
}


# 声学特征提取的时间步长（秒）
_TIME_STEP = 0.01


# gender-independent 缩放系数 alpha 的允许范围
_ALPHA_MIN = 0.1
_ALPHA_MAX = 1.0


# WORLD 分析/合成统一使用的帧周期（毫秒）
_WORLD_FRAME_PERIOD = 5.0


def _load_audio(input_path):
    """读取音频并统一转为单声道。

    返回 (y, sr)，其中 y 为 float32 波形，sr 为原始采样率。
    """
    y, sr = librosa.load(input_path, sr=None, mono=True)
    return y, sr


# 重要：测量“匿名化后”语音的 F0 时，必须使用宽范围的 pitch_floor
# （例如 30 Hz）。因为 alpha < 0.5 时，缩放后的基频会落到默认的
# 男声 floor=75 / 女声 floor=100 之下，parselmouth 会把这些帧误判为
# 清音（或产生倍频误判），导致 F0 统计失真。任务 5 的实验对比脚本
# 应统一用足够低的 floor 来测量原始与匿名化语音。
def _extract_f0(sound, gender):
    """用 parselmouth 提取 F0 轨迹。

    返回 (times, f0)：times 为帧时间（秒），f0 为对应基频（Hz）。
    清音帧或提取失败处的 F0 统一置 0，缩放后仍保持 0。
    """
    floor, ceiling = _PITCH_RANGE[gender]
    pitch = sound.to_pitch_ac(
        time_step=_TIME_STEP,
        pitch_floor=floor,
        pitch_ceiling=ceiling,
    )
    times = np.asarray(pitch.xs(), dtype=np.float64)
    f0 = np.asarray(pitch.selected_array["frequency"], dtype=np.float64)
    f0 = np.nan_to_num(f0, nan=0.0, posinf=0.0, neginf=0.0)
    return times, f0


def _extract_formants(sound, gender):
    """用 parselmouth 提取 F1-F5 共振峰轨迹。

    返回 (times, formants)：formants 形状为 (5, n_frames)，
    行顺序依次为 F1..F5。未检测到的帧取 0。
    """
    formant = sound.to_formant_burg(
        time_step=_TIME_STEP,
        max_number_of_formants=5,
        maximum_formant=_MAX_FORMANT[gender],
    )
    times = np.asarray(formant.xs(), dtype=np.float64)
    formants = np.empty((5, len(times)), dtype=np.float64)
    for idx in range(5):
        number = idx + 1
        values = np.array(
            [formant.get_value_at_time(number, t) for t in times],
            dtype=np.float64,
        )
        formants[idx] = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
    return times, formants


def resolve_backend(backend):
    """确定实际使用的重建后端。

    backend=None 时优先使用 pyworld，导入失败则回退 librosa；
    backend="world" 时若 pyworld 不可用则直接抛出 ImportError；
    backend="librosa" 时直接使用 librosa。
    """
    if backend is None:
        try:
            import pyworld  # noqa: F401
            return "world"
        except ImportError:
            return "librosa"
    if backend == "world":
        import pyworld  # noqa: F401
        return "world"
    if backend == "librosa":
        return "librosa"
    raise ValueError("backend 只能是 'world'、'librosa' 或 None")


def _interp_f0_to_world(t_pw, f0_times, f0, alpha, f0_pw):
    """把 parselmouth 的 F0 插值到 WORLD 帧时间网格，并处理清音帧。

    - parselmouth 的 0 表示清音，插值前先剔除，禁止跨清音区间补值。
    - WORLD 判定为清音的帧强制置 0。
    - WORLD 判定有声但 parselmouth 没有有效 F0 时，回退 WORLD F0 × alpha。
    """
    f0_times = np.asarray(f0_times, dtype=np.float64)
    f0 = np.asarray(f0, dtype=np.float64)
    t_pw = np.asarray(t_pw, dtype=np.float64)
    f0_pw = np.asarray(f0_pw, dtype=np.float64)

    interp_scaled = np.full_like(t_pw, np.nan, dtype=np.float64)
    voiced = f0 > 0.0
    if voiced.any():
        # 只在连续有声段内插值，禁止跨清音区间补值
        indices = np.flatnonzero(voiced)
        gaps = np.flatnonzero(np.diff(indices) != 1)
        starts = np.concatenate(([indices[0]], indices[gaps + 1]))
        ends = np.concatenate((indices[gaps], [indices[-1]]))
        for start, end in zip(starts, ends):
            seg_t = f0_times[start:end + 1]
            seg_f = f0[start:end + 1] * alpha
            # 只在有声段自身时间范围内插值，不扩展到相邻清音帧
            in_seg = (t_pw >= seg_t[0] - 1e-9) & (t_pw <= seg_t[-1] + 1e-9)
            if seg_t.size == 1:
                interp_scaled[in_seg] = seg_f[0]
            else:
                interp_scaled[in_seg] = np.interp(t_pw[in_seg], seg_t, seg_f)

    world_voiced = f0_pw > 0.0
    f0_for_synth = np.where(world_voiced & np.isfinite(interp_scaled), interp_scaled, 0.0)

    # WORLD 有声但 parselmouth 无有效值（清音区间或插值失败）时回退 WORLD F0 × alpha
    fallback = world_voiced & (~np.isfinite(f0_for_synth) | (f0_for_synth <= 0.0))
    f0_for_synth[fallback] = f0_pw[fallback] * alpha
    return f0_for_synth


def _warp_spectral_envelope(sp, alpha):
    """沿频率轴压缩频谱包络，等价于把共振峰整体乘以 alpha。

    新包络在归一化频率 g 处的取值取旧包络在 g / alpha 处的取值；
    超出旧包络最高频率的部分用该帧包络最小值填充，模拟高频能量衰减。
    """
    n_bins = sp.shape[1]
    grid = np.linspace(0.0, 1.0, n_bins, dtype=np.float64)
    sample_pos = grid / alpha
    valid = sample_pos <= 1.0
    warped = np.empty_like(sp, dtype=np.float64)
    for t in range(sp.shape[0]):
        frame = sp[t]
        floor = float(frame.min())
        if np.any(valid):
            warped[t, valid] = np.interp(sample_pos[valid], grid, frame)
        warped[t, ~valid] = floor
    return warped


def _finalize_waveform(y_out, target_len):
    """裁剪或补齐波形到目标长度，并限制在 [-1, 1] 内。"""
    y_out = np.asarray(y_out, dtype=np.float64)
    if len(y_out) > target_len:
        y_out = y_out[:target_len]
    elif len(y_out) < target_len:
        y_out = np.pad(y_out, (0, target_len - len(y_out)))
    y_out = np.clip(y_out, -1.0, 1.0)
    return y_out.astype(np.float32)


def _reconstruct_with_pyworld(y, sr, alpha, gender, f0_times, f0):
    """主重建方案：用 pyworld 重新合成波形。

    用 parselmouth F0 × alpha 作为合成基频，仅对频谱包络做频率轴压缩，
    AP 保持原始值；F0/SP/AP 的帧数在合成前做一致性检查。
    """
    import pyworld as pw

    y64 = y.astype(np.float64)
    f0_floor, f0_ceil = _PITCH_RANGE[gender]

    # pyworld 提取原始 F0 与帧时间（统一 5 ms 帧周期）
    f0_pw, t_pw = pw.harvest(
        y64,
        sr,
        f0_floor=f0_floor,
        f0_ceil=f0_ceil,
        frame_period=_WORLD_FRAME_PERIOD,
    )

    # parselmouth F0 × alpha 插值到 WORLD 时间网格，并保留清音帧标记
    f0_for_synth = _interp_f0_to_world(t_pw, f0_times, f0, alpha, f0_pw)

    # 提取频谱包络与非周期成分（时间网格与 harvest 一致，均为 5 ms）
    sp = pw.cheaptrick(y64, f0_pw, t_pw, sr)
    ap = pw.d4c(y64, f0_pw, t_pw, sr)

    n_world_frames = f0_pw.shape[0]
    if f0_for_synth.shape[0] != n_world_frames:
        raise ValueError("F0 插值后的帧数与 WORLD 帧数不一致")
    if sp.shape[0] != n_world_frames or ap.shape[0] != n_world_frames:
        raise ValueError("SP/AP 帧数与 WORLD F0 帧数不一致")

    # 共振峰缩放：仅把频谱包络沿频率轴压缩，AP 不变
    sp_warped = _warp_spectral_envelope(sp, alpha)

    # 合成新波形
    y_out = pw.synthesize(
        f0_for_synth,
        sp_warped,
        ap,
        sr,
        frame_period=_WORLD_FRAME_PERIOD,
    )
    return _finalize_waveform(y_out, len(y))


def _reconstruct_with_librosa(y, sr, alpha):
    """回退方案：用 librosa 的相位声码器做整体音高搬移。

    n_steps = 12 * log2(alpha) 个半音，相当于把 F0 与共振峰同时
    乘以 alpha，逼近论文的核心缩放效果。
    """
    n_steps = 12.0 * np.log2(alpha)
    if abs(n_steps) < 1e-9:
        return _finalize_waveform(y, len(y))
    y_out = librosa.effects.pitch_shift(
        y=y,
        sr=sr,
        n_steps=n_steps,
        bins_per_octave=12,
    )
    return _finalize_waveform(y_out, len(y))


def anonymize_audio(input_path, output_path, alpha=0.5, gender="male", backend=None):
    """对音频执行 Formant/F0 缩放匿名化，并把结果写入 wav。

    参数：
        input_path: 输入音频路径。
        output_path: 输出 wav 路径。
        alpha: gender-independent 缩放系数，范围 0.1-1.0，默认 0.5。
        gender: 说话人性别，可选 "male" 或 "female"。
        backend: 重建后端，None 表示自动探测，"world" 或 "librosa" 表示强制指定。

    返回：
        output_path。
    """
    if alpha < _ALPHA_MIN or alpha > _ALPHA_MAX:
        raise ValueError("alpha 必须在 0.1 到 1.0 之间")
    if gender not in _PITCH_RANGE:
        raise ValueError("gender 只能是 'male' 或 'female'")

    # 读取音频
    y, sr = _load_audio(input_path)

    # alpha=1 表示不缩放，直接写出原波形，避免重合成引入伪影
    if abs(alpha - 1.0) < 1e-9:
        sf.write(output_path, y, sr)
        return output_path

    # 确定重建后端
    backend_name = resolve_backend(backend)

    sound = parselmouth.Sound(y.astype(np.float64), sampling_frequency=sr)

    # 提取 F0（F1-F5 提取只用于实验验证，不进入重建主流程）
    f0_times, f0 = _extract_f0(sound, gender)

    # 重建：F0 缩放 + SP 频率轴压缩，AP 保持原始值
    if backend_name == "world":
        y_out = _reconstruct_with_pyworld(y, sr, alpha, gender, f0_times, f0)
    else:
        y_out = _reconstruct_with_librosa(y, sr, alpha)

    # 保存 wav
    sf.write(output_path, y_out, sr)

    return output_path
