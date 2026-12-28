"""同一段录音：比较真正的重采样与只改文件头。仅写入专用实验目录。"""
from pathlib import Path
import csv
import numpy as np
import soundfile as sf
import librosa

ROOT = Path(__file__).resolve().parents[1]
source = ROOT / 'projects/silentcipher/examples/colab/test.wav'
out = ROOT / 'results/lesson02'


def main():
    x, sr = sf.read(source, dtype='float32')
    assert sr == 32000 and x.shape == (480000,)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, rate in [('resample_16k', 16000), ('resample_8k', 8000), ('header_only_16k', 16000)]:
        # 最后一组是故意做错的对照：保留原始数据，只改播放采样率。
        y = x if name.startswith('header') else librosa.resample(x, orig_sr=sr, target_sr=rate)
        assert np.isfinite(y).all()
        target = out / (name + '.wav')
        sf.write(target, y, rate, subtype='PCM_16')
        saved, saved_rate = sf.read(target, dtype='float32')
        duration = len(saved) / saved_rate
        assert saved_rate == rate and len(saved) == len(y)
        assert duration == (30 if name.startswith('header') else 15)
        if name.startswith('header'):
            np.testing.assert_array_equal(saved, x)
        rows.append([target.name, saved_rate, len(saved), duration])
        print(*rows[-1])
    with (out / 'measurements.csv').open('w', newline='', encoding='utf-8') as f:
        csv.writer(f).writerows([['file', 'rate_hz', 'frames', 'seconds'], *rows])


if __name__ == '__main__':
    main()
