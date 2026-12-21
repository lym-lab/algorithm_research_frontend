import os
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"

import numpy as np
import librosa
import soundfile as sf
import os
import argparse
import csv

from step2_embed_extract_ui import (extract_watermark, generate_watermark, ber_nc,
                                    DELTA, FRAME_LEN, _load_audio)

# 论文 2.3 提取 + 改进项"多数表决" (improved 模式专用: 同一位冗余嵌入多次, 按列取多数)
def majority_vote(W_extracted, W_original):
    W_extracted = np.asarray(W_extracted)
    W_original = np.asarray(W_original)
    orig_len = len(W_original)
    num_repeats = len(W_extracted) // orig_len
    if num_repeats == 0:
        return W_extracted
    W_trimmed = W_extracted[:num_repeats * orig_len]
    W_reshaped = W_trimmed.reshape(num_repeats, orig_len)
    return (np.mean(W_reshaped, axis=0) > 0.5).astype(int)

def attack_lowpass(y, sr, cutoff):
    """FFT 理想低通: 对长信号远快于 filtfilt。
    用 numpy FFT 构造 4 阶 Butterworth 幅频响应, O(N log N) 完成滤波。"""
    from numpy.fft import rfft, irfft
    n = len(y)
    freqs = np.arange(n // 2 + 1) * (sr / n)
    fc = cutoff
    # 4 阶 Butterworth: |H|^2 = 1 / (1 + (f/fc)^8)
    h = 1.0 / np.sqrt(1.0 + (freqs / fc) ** 8)
    Y = rfft(y)
    Y = Y * h
    return irfft(Y, n=n)

def _requantize_unused(y, rate=0.1):
    """论文 Q_1: 量化率 0.1 的重新量化 (缩放到低比特再还原)。"""
    q = np.round(y / rate) * rate
    return q

def build_attacks(y, sr):
    """返回 {攻击名: 攻击后信号}。覆盖论文 Table 2/6 的攻击集。
    时间轴类攻击(裁剪/插入)在提取前按论文恢复方式(对应位置补零)还原时间轴。"""
    attacks = {}
    # 1. 加噪 30dB (论文 N_1)
    noise = np.random.default_rng(42).normal(0, np.sqrt(np.mean(y**2) / (10**(30/10))), len(y))
    attacks["加噪30dB(N_1)"] = y + noise
    # 2. 低通滤波 18k/10k/8k (论文 F_18/F_10/F_8)
    for fc, tag in [(18000, "F_18"), (10000, "F_10"), (8000, "F_8")]:
        if fc < sr / 2:
            attacks[f"低通{fc//1000}k({tag})"] = attack_lowpass(y, sr, fc)
    # 3. 重量化0.1 (论文 Q_1: 模拟低比特采样量化, 量化步长 0.1/255)
    attacks["重量化0.1(Q_1)"] = np.round(y / (0.1 / 255.0)) * (0.1 / 255.0)
    # 4. 重采样 22.05k/32k/88.2k -> 回 sr (论文 S_1/S_2/S_3)
    # 用 scipy.signal.resample_poly (纯 C 实现) 替代 librosa.resample (numba JIT 首调极慢)
    from scipy.signal import resample_poly
    from math import gcd
    for target, tag in [(22050, "S_1"), (32000, "S_2"), (88200, "S_3")]:
        if target != sr:
            g1 = gcd(sr, target)
            yr = resample_poly(y, target // g1, sr // g1)
            g2 = gcd(target, sr)
            yr = resample_poly(yr, sr // g2, target // g2)
            attacks[f"重采样{target//1000 if target>=1000 else target/1000}k({tag})"] = yr
    # 5. 裁剪 1000 点 头/中/尾 (论文 C_1/C_2/C_3, 时间轴类: 提取前补零还原)
    n = len(y)
    attacks["裁剪头1000点(C_1)"] = y[1000:]
    mid = n // 2
    attacks["裁剪中1000点(C_2)"] = np.concatenate([y[:mid-500], y[mid+500:]])
    attacks["裁剪尾1000点(C_3)"] = y[:-1000]
    # 6. 裁剪头1秒 / 插入0.5s静音 (时间轴类, 提取前补零还原)
    attacks["裁剪头1秒"] = y[int(sr):]
    silence = np.zeros(int(sr * 0.5))
    attacks["插入0.5s静音"] = np.concatenate([y[:n//2], silence, y[n//2:]])
    return attacks

def run_attacks(music_path, embed_speech, verify_list=None, mode="improved",
                out_csv="attack_results.csv", do_mp3=False, mp3_bps=32):
    # 用 step2 的 _load_audio: 非 WAV 先 ffmpeg 解码成临时 WAV 再 soundfile 读,
    # 避免 librosa/audioread 子进程在受限环境挂起
    y, sr = _load_audio(music_path, None)
    if verify_list is None:
        verify_list = []
    elif isinstance(verify_list, str):
        verify_list = [verify_list]
    W_embed = generate_watermark(embed_speech)
    print(f"音乐: {music_path} ({len(y)/sr:.1f}s, {sr}Hz)")
    print(f"模式: {mode} | 嵌入语音: {embed_speech}" + (f" | 验证语音: {', '.join(verify_list)}" if verify_list else ""))
    print(f"水印位长: {len(W_embed)}\n")

    W_ext = extract_watermark(music_path, mode=mode)

    rows = []
    n_orig = len(y)

    def restore_timeline(y_att, tag):
        if len(y_att) >= n_orig:
            return y_att
        missing = n_orig - len(y_att)
        if missing == int(sr):
            return np.concatenate([np.zeros(int(sr)), y_att])
        if tag.endswith("C_3)"):
            return np.concatenate([y_att, np.zeros(missing)])
        if tag.endswith("C_1)"):
            return np.concatenate([np.zeros(1000), y_att])
        if tag.endswith("C_2)"):
            mid = n_orig // 2
            left = y_att[:mid - 500]
            return np.concatenate([left, np.zeros(1000), y_att[mid - 500:]])
        return np.concatenate([y_att, np.zeros(missing)])

    def _eval_one(W_ext_a, W_src):
        if mode == "improved":
            W_voted = majority_vote(W_ext_a, W_src)
            W_ref = np.resize(W_src, len(W_voted))
        else:
            W_voted = W_ext_a
            W_ref = W_src[:len(W_ext_a)]
        return ber_nc(W_voted, W_ref)

    def evaluate(tag, y_att, W_ext_a):
        results = {}
        eb = _eval_one(W_ext_a, W_embed)
        results["嵌入版"] = eb
        verify_results = {}
        for vs in verify_list:
            W_v = generate_watermark(vs)
            verify_results[vs] = _eval_one(W_ext_a, W_v)
        row = [tag, eb[0], eb[1]]
        for vs in verify_list:
            row += [verify_results[vs][0], verify_results[vs][1]]
        rows.append(tuple(row))
        parts = ["【" + tag + "】嵌入版 BER:%.4f NC:%.4f" % eb]
        for vs in verify_list:
            v = verify_results[vs]
            parts.append(f"{vs} BER:{v[0]:.4f} NC:{v[1]:.4f}")
        print(" | ".join(parts))
        return results

    print("=== 无攻击基准 ===")
    evaluate("无攻击", y, W_ext)

    print("\n=== 攻击测试 ===")
    attacks = build_attacks(y, sr)
    # 反证实验: 不补零、直接对裁剪后信号分帧提取 -> 帧边界整体错位, 预期 BER≈0.5
    # 用于佐证论文 Table 6 的评测必然采用了"补零还原时间轴"的对齐方式
    counter_tags = {t: a for t, a in attacks.items() if a is not y and len(a) < n_orig}

    for tag, y_att in attacks.items():
        y_eval = restore_timeline(y_att, tag)
        # 直接在内存中分帧提取, 避免写临时文件
        n_fr = len(y_eval) // 8192
        seg = y_eval[:n_fr * 8192].reshape(n_fr, 8192)
        import pywt as _pywt
        _wl = "db4" if mode == "improved" else "db1"
        a1, _ = _pywt.dwt(seg, _wl, axis=1, mode="periodization")
        aE2, _ = _pywt.dwt(a1, _wl, axis=1, mode="periodization")
        W_ext_a = (np.floor(np.linalg.norm(aE2, axis=1) / DELTA).astype(np.int64) % 2)
        evaluate(tag, y_eval, W_ext_a)

    if counter_tags:
        print("\n=== 反证实验: 不补零直接分帧(帧边界错位) ===")
        for tag, y_att in counter_tags.items():
            n_fr = len(y_att) // FRAME_LEN
            seg = y_att[:n_fr * FRAME_LEN].reshape(n_fr, FRAME_LEN)
            a1, _ = _pywt.dwt(seg, _wl, axis=1, mode="periodization")
            aE2, _ = _pywt.dwt(a1, _wl, axis=1, mode="periodization")
            W_ext_a = (np.floor(np.linalg.norm(aE2, axis=1) / DELTA).astype(np.int64) % 2)
            ctr = "（反证,不补零）" + tag
            evaluate(ctr, y_att, W_ext_a)

    if do_mp3:
        import subprocess, shutil
        mp3_in = "attack_input.flac"
        sf.write(mp3_in, y, sr, format="FLAC")
        mp3_out = f"attack_mp3_{mp3_bps}k.mp3"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", mp3_in,
                        "-b:a", f"{mp3_bps}k", mp3_out], check=True)
        y_mp3, _ = _load_audio(mp3_out, None)
        n_fr = len(y_mp3) // FRAME_LEN
        seg = y_mp3[:n_fr * FRAME_LEN].reshape(n_fr, FRAME_LEN)
        a1, _ = _pywt.dwt(seg, _wl, axis=1, mode="periodization")
        aE2, _ = _pywt.dwt(a1, _wl, axis=1, mode="periodization")
        W_ext_mp3 = (np.floor(np.linalg.norm(aE2, axis=1) / DELTA).astype(np.int64) % 2)
        evaluate(f"MP3_{mp3_bps}kbps", y_mp3, W_ext_mp3)

    # 跨版本水印本身位差异 (不经音乐)
    for vs in verify_list:
        W_v = generate_watermark(vs)
        n0 = min(len(W_embed), len(W_v))
        print(f"\n【水印位差异率(不经音乐)】 嵌入版 vs {vs}: {np.mean(W_embed[:n0] != W_v[:n0]):.4f}")

    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        header = ["攻击", "嵌入版BER", "嵌入版NC"]
        for vs in verify_list:
            header += [f"{vs}_BER", f"{vs}_NC"]
        w.writerow(header)
        for r in rows:
            w.writerow([r[0]] + [f"{x:.4f}" for x in r[1:]])
    print(f"\n结果已保存: {out_csv}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--music", default="watermarked_music.flac")
    ap.add_argument("--embed-speech", default="version1.m4a")
    ap.add_argument("--verify-speech", action="append", default=None,
                    help="验证语音, 可多次传入")
    ap.add_argument("--mode", default="improved", choices=["improved", "paper"])
    ap.add_argument("--out-csv", default="attack_results.csv")
    ap.add_argument("--mp3", action="store_true", help="附加 MP3 压缩攻击")
    ap.add_argument("--mp3-bps", type=int, default=32)
    args = ap.parse_args()
    run_attacks(args.music, args.embed_speech, args.verify_speech, args.mode,
                args.out_csv, do_mp3=args.mp3, mp3_bps=args.mp3_bps)
