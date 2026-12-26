"""生成 3 秒单声道测试信号。仅用数学合成，无录音、词句或音乐。"""
from pathlib import Path
import wave

import numpy as np
from scipy.signal import iirpeak, lfilter


def synthesize():
    rate = 16000
    output = np.zeros(3 * rate)
    rng = np.random.default_rng(37032)
    # 四段具有不同共振峰的脉冲响应，模拟语音能量的起伏。
    for begin, duration, f0, formants in [
        (0.14, 0.55, 134, [680, 1180, 2560]),
        (0.77, 0.61, 127, [400, 2010, 2720]),
        (1.54, 0.48, 143, [520, 1430, 2380]),
        (2.15, 0.68, 121, [360, 970, 2180]),
    ]:
        t = np.arange(round(rate * duration)) / rate
        phase = np.cumsum(f0 * (1.055 - 0.13 * t / duration)) / rate
        source = np.exp(-28 * (phase % 1)) + 0.003 * rng.standard_normal(t.size)
        signal = sum(gain * lfilter(*iirpeak(freq, freq / 100, fs=rate), source)
                     for freq, gain in zip(formants, (1., .42, .16)))
        envelope = np.sin(np.pi * t / duration) ** 1.1
        start = round(rate * begin)
        output[start:start + t.size] = 0.52 * envelope * signal / np.abs(signal).max()
    return rate, np.rint(output * 32767).astype('<i2')


if __name__ == "__main__":
    path = Path(__file__).with_name("input.wav")
    if path.exists():
        raise SystemExit("input.wav 已存在。需要重新生成时，请把脚本复制到空目录再运行。")
    rate, pcm = synthesize()
    with wave.open(str(path), 'wb') as wav:
        wav.setparams((1, 2, rate, len(pcm), "NONE", "not compressed"))
        wav.writeframes(pcm.tobytes())
