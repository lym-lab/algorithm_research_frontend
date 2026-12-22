# -*- coding: utf-8 -*-
"""实验对比脚本：比较 alpha=1.0 与 alpha=0.5 的 F0 与 F1-F3 变化。

用法示例：
    python experiment_compare.py public/samples/speaker_anonymization/input.wav --gender male
    python experiment_compare.py public/samples/speaker_anonymization/input.wav --gender male --backend librosa

说明：
- 默认只比较 alpha=1.0（原始参考）与 alpha=0.5（当前默认）。
- 默认使用 WORLD 后端；WORLD 不可用时直接报错，不静默回退 librosa。
- F0 测量使用宽范围 pitch floor（30 Hz），避免缩放后基频低于默认性别下限而被误判为清音。
- F1-F3 只统计有效、有声且能量足够高的帧，并进行输入输出帧对齐比较。
"""

import argparse
import os
import shutil
import sys
import tempfile
import time
import warnings

import librosa
import numpy as np
import parselmouth
import soundfile as sf

from anonymize import anonymize_audio, resolve_backend


# 忽略 librosa 1.0 内部弃用告警，保持实验输出干净
warnings.filterwarnings("ignore", category=FutureWarning, module="librosa.effects")


# 测量匿名化后语音必须使用的宽范围基频区间
_PITCH_FLOOR = 30.0
_PITCH_CEILING = 600.0

# 共振峰提取上限频率（按性别）
_MAX_FORMANT = {"male": 5000.0, "female": 5500.0}

# 声学特征提取时间步长（秒）
_TIME_STEP = 0.01


def _load_mono(path):
    """读取音频并转为单声道，返回 (y, sr)。"""
    y, sr = sf.read(path, dtype="float64")
    if y.ndim > 1:
        y = y.mean(axis=1)
    return y, sr


def _f0_track(path, method="ac", octave_jump_cost=0.35):
    """提取宽范围 F0 轨迹，返回 (times, f0)，清音帧 F0 为 0。"""
    y, sr = _load_mono(path)
    if method == "pyin":
        hop_length = max(1, int(round(sr * _TIME_STEP)))
        f0, voiced_flag, _ = librosa.pyin(
            y,
            fmin=_PITCH_FLOOR,
            fmax=_PITCH_CEILING,
            sr=sr,
            hop_length=hop_length,
        )
        f0 = np.where(voiced_flag, f0, 0.0)
        f0 = np.nan_to_num(f0, nan=0.0, posinf=0.0, neginf=0.0)
        times = np.arange(f0.shape[0], dtype=np.float64) * _TIME_STEP
        return times, f0

    sound = parselmouth.Sound(y, sampling_frequency=sr)
    pitch = sound.to_pitch_ac(
        time_step=_TIME_STEP,
        pitch_floor=_PITCH_FLOOR,
        pitch_ceiling=_PITCH_CEILING,
        octave_jump_cost=octave_jump_cost,
    )
    times = np.asarray(pitch.xs(), dtype=np.float64)
    f0 = np.asarray(pitch.selected_array["frequency"], dtype=np.float64)
    f0 = np.nan_to_num(f0, nan=0.0, posinf=0.0, neginf=0.0)
    return times, f0


def _f0_stats(times, f0):
    """对有声帧统计 F0 均值、标准差、中位数。"""
    voiced = np.asarray(f0, dtype=np.float64)
    voiced = voiced[np.isfinite(voiced) & (voiced > 0.0)]
    if voiced.size == 0:
        return {
            "mean": float("nan"),
            "std": float("nan"),
            "median": float("nan"),
            "voiced_frames": 0,
        }
    return {
        "mean": float(voiced.mean()),
        "std": float(voiced.std()),
        "median": float(np.median(voiced)),
        "voiced_frames": int(voiced.size),
    }


def _frame_rms(y, sr, times, window=0.025):
    """计算每个帧时间附近的 RMS，用于过滤低能量帧。"""
    half = max(1, int(round(sr * window / 2.0)))
    indices = np.clip(np.rint(np.asarray(times) * sr).astype(np.int64), 0, len(y) - 1)
    rms = np.empty(indices.shape, dtype=np.float64)
    for idx, center in enumerate(indices):
        lo = max(0, center - half)
        hi = min(len(y), center + half)
        segment = y[lo:hi]
        rms[idx] = float(np.sqrt(np.mean(segment ** 2))) if segment.size else 0.0
    return rms


def _formant_analysis(path, gender):
    """提取 F1-F3 轨迹，并给出有声掩码与帧能量。"""
    y, sr = _load_mono(path)
    sound = parselmouth.Sound(y, sampling_frequency=sr)
    pitch = sound.to_pitch_ac(
        time_step=_TIME_STEP,
        pitch_floor=_PITCH_FLOOR,
        pitch_ceiling=_PITCH_CEILING,
    )
    formant = sound.to_formant_burg(
        time_step=_TIME_STEP,
        max_number_of_formants=5,
        maximum_formant=_MAX_FORMANT[gender],
    )
    times = np.asarray(formant.xs(), dtype=np.float64)

    values = {}
    for number in (1, 2, 3):
        vals = np.array(
            [formant.get_value_at_time(number, t) for t in times],
            dtype=np.float64,
        )
        vals[~np.isfinite(vals)] = np.nan
        vals[vals <= 0.0] = np.nan
        values[number] = vals

    f0 = np.array([pitch.get_value_at_time(t) for t in times], dtype=np.float64)
    voiced = np.isfinite(f0) & (f0 > 0.0)
    rms = _frame_rms(y, sr, times)
    return times, values, voiced, rms


def _valid_mask(voiced, rms):
    """有声且能量足够高的帧才参与共振峰统计。"""
    if rms.size == 0:
        return np.zeros_like(voiced, dtype=bool)
    energy_floor = float(np.percentile(rms, 25))
    return voiced & (rms > energy_floor)


def _valid_formant_stats(values, valid_mask):
    """对有效帧统计共振峰均值、中位数与有效帧数。"""
    vals = np.asarray(values, dtype=np.float64)[valid_mask]
    vals = vals[np.isfinite(vals) & (vals > 0.0)]
    if vals.size == 0:
        return {"mean": float("nan"), "median": float("nan"), "n": 0}
    return {
        "mean": float(vals.mean()),
        "median": float(np.median(vals)),
        "n": int(vals.size),
    }


def _resample_track(src_times, src_values, target_times):
    """把一条轨迹按有效值插值到目标时间网格，返回 NaN 数组。"""
    src_times = np.asarray(src_times, dtype=np.float64)
    src_values = np.asarray(src_values, dtype=np.float64)
    target_times = np.asarray(target_times, dtype=np.float64)
    valid = np.isfinite(src_values)
    if valid.sum() == 0:
        return np.full(target_times.shape, np.nan, dtype=np.float64)
    lo = src_times[valid].min()
    hi = src_times[valid].max()
    out = np.interp(target_times, src_times[valid], src_values[valid])
    out[(target_times < lo) | (target_times > hi)] = np.nan
    return out


def _aligned_formant_compare(in_times, in_vals, out_times, out_vals, valid_in):
    """把输出共振峰对齐到输入时间网格后，逐帧比较比值与 MAE。"""
    out_resampled = _resample_track(out_times, out_vals, in_times)
    mask = valid_in & np.isfinite(in_vals) & np.isfinite(out_resampled)
    if mask.sum() == 0:
        return {"n": 0, "ratio_median": float("nan"), "mae_hz": float("nan")}
    ratio = out_resampled[mask] / in_vals[mask]
    mae = float(np.mean(np.abs(out_resampled[mask] - in_vals[mask])))
    return {
        "n": int(mask.sum()),
        "ratio_median": float(np.median(ratio)),
        "mae_hz": mae,
    }


def _fmt(value):
    """把数值格式化为一位小数，非有限值显示为 n/a。"""
    return "n/a" if not np.isfinite(value) else "%.1f" % value


def _fmt_ratio(value):
    """把比值格式化为两位小数，非有限值显示为 n/a。"""
    return "n/a" if not np.isfinite(value) else "%.2f" % value


def _require_backend(backend):
    """校验后端可用性；world 不可用时直接报错退出。"""
    if backend == "world":
        try:
            resolve_backend("world")
        except ImportError:
            print("错误：--backend world 需要安装 pyworld（pip install pyworld）。", file=sys.stderr)
            sys.exit(1)
    else:
        resolve_backend("librosa")


def main():
    parser = argparse.ArgumentParser(description="对比不同 alpha 下 F0 与 F1-F3 的变化。")
    parser.add_argument("audio_path", help="输入音频路径。")
    parser.add_argument("--gender", default="male", choices=["male", "female"], help="说话人性别，默认 male。")
    parser.add_argument("--alphas", nargs="+", type=float, default=[1.0, 0.5], help="缩放系数列表，默认 1.0 0.5。")
    parser.add_argument("--backend", choices=["world", "librosa"], default="world", help="重建后端，默认 world。")
    parser.add_argument("--f0-method", choices=["ac", "pyin"], default="ac", help="F0 提取方法：ac=parselmouth 自相关，pyin=librosa.pyin。默认 ac。")
    parser.add_argument("--octave-jump-cost", type=float, default=0.35, help="parselmouth to_pitch_ac 的倍频跳变代价，默认 0.35。")
    args = parser.parse_args()

    _require_backend(args.backend)

    info = sf.info(args.audio_path)
    input_sr = int(info.samplerate)
    input_dur = float(info.duration)

    # 原始音频的 F0 与 F1-F3 参考
    orig_f0_times, orig_f0 = _f0_track(args.audio_path, method=args.f0_method, octave_jump_cost=args.octave_jump_cost)
    orig_f0_stats = _f0_stats(orig_f0_times, orig_f0)

    in_times, in_vals, in_voiced, in_rms = _formant_analysis(args.audio_path, args.gender)
    in_valid = _valid_mask(in_voiced, in_rms)
    orig_formants = {n: _valid_formant_stats(in_vals[n], in_valid) for n in (1, 2, 3)}

    # 在临时目录中生成各 alpha 的输出，结束后统一清理
    work_dir = tempfile.mkdtemp(prefix="experiment_")
    rows = []
    try:
        for alpha in args.alphas:
            out_path = os.path.join(work_dir, "alpha_%s.wav" % alpha)
            start = time.perf_counter()
            anonymize_audio(
                args.audio_path,
                out_path,
                alpha=alpha,
                gender=args.gender,
                backend=args.backend,
            )
            elapsed = time.perf_counter() - start

            out_info = sf.info(out_path)
            _, out_f0 = _f0_track(out_path, method=args.f0_method, octave_jump_cost=args.octave_jump_cost)
            out_f0_stats = _f0_stats(np.arange(out_f0.shape[0], dtype=np.float64) * _TIME_STEP, out_f0)

            out_times, out_vals, out_voiced, out_rms = _formant_analysis(out_path, args.gender)
            out_valid = _valid_mask(out_voiced, out_rms)
            out_formants = {n: _valid_formant_stats(out_vals[n], out_valid) for n in (1, 2, 3)}
            aligned = {
                n: _aligned_formant_compare(in_times, in_vals[n], out_times, out_vals[n], in_valid)
                for n in (1, 2, 3)
            }

            rows.append(
                {
                    "alpha": alpha,
                    "elapsed": elapsed,
                    "out_sr": int(out_info.samplerate),
                    "out_dur": float(out_info.duration),
                    "f0": out_f0_stats,
                    "formants": out_formants,
                    "aligned": aligned,
                }
            )
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    # 打印原始参考信息与运行信息
    print("输入文件: %s" % args.audio_path)
    print("后端: %s  输入采样率: %d Hz  输入时长: %.3f s" % (args.backend, input_sr, input_dur))
    print("原始音频: F0 均值=%.1f Hz, 标准差=%.1f Hz, 中位数=%.1f Hz, 有声帧=%d" % (
        orig_f0_stats["mean"], orig_f0_stats["std"], orig_f0_stats["median"], orig_f0_stats["voiced_frames"],
    ))
    print("原始共振峰: F1 中位数=%.1f Hz(%d帧), F2 中位数=%.1f Hz(%d帧), F3 中位数=%.1f Hz(%d帧)" % (
        orig_formants[1]["median"], orig_formants[1]["n"],
        orig_formants[2]["median"], orig_formants[2]["n"],
        orig_formants[3]["median"], orig_formants[3]["n"],
    ))
    print()

    # F0 对比表
    header = ["alpha", "处理耗时(s)", "输出时长(s)", "F0均值(原始→输出)", "F0标准差(原始→输出)", "F0中位数(原始→输出)"]
    table = [header]
    for row in rows:
        table.append([
            "%.1f" % row["alpha"],
            "%.3f" % row["elapsed"],
            "%.3f" % row["out_dur"],
            "%s → %s" % (_fmt(orig_f0_stats["mean"]), _fmt(row["f0"]["mean"])),
            "%s → %s" % (_fmt(orig_f0_stats["std"]), _fmt(row["f0"]["std"])),
            "%s → %s" % (_fmt(orig_f0_stats["median"]), _fmt(row["f0"]["median"])),
        ])
    widths = [max(len(cell) for cell in column) for column in zip(*table)]
    for line in table:
        print("  ".join(cell.ljust(widths[idx]) for idx, cell in enumerate(line)))

    print()

    # F1-F3 对比表
    header = ["alpha", "F1中位数(原始→输出)", "F1有效帧", "F1对齐比值", "F1 MAE(Hz)", "F2中位数(原始→输出)", "F2有效帧", "F2对齐比值", "F2 MAE(Hz)", "F3中位数(原始→输出)", "F3有效帧", "F3对齐比值", "F3 MAE(Hz)"]
    table = [header]
    for row in rows:
        cells = ["%.1f" % row["alpha"]]
        for number in (1, 2, 3):
            cells.append("%s → %s" % (_fmt(orig_formants[number]["median"]), _fmt(row["formants"][number]["median"])))
            cells.append(str(row["formants"][number]["n"]))
            cells.append(_fmt_ratio(row["aligned"][number]["ratio_median"]))
            cells.append(_fmt(row["aligned"][number]["mae_hz"]))
        table.append(cells)
    widths = [max(len(cell) for cell in column) for column in zip(*table)]
    for line in table:
        print("  ".join(cell.ljust(widths[idx]) for idx, cell in enumerate(line)))


if __name__ == "__main__":
    main()
