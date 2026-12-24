from pathlib import Path

import librosa
import librosa.display
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
ORIGINAL_WAV = ROOT / "data/sample/english_test/utt1.wav"
ANONYMIZED_WAV = ROOT / "results/speech/tts_demo/english_test/utt1.wav"
OUTPUT_FIGURE = ROOT / "results/figures/english_test_case.png"


def load_audio(path: Path):
    y, sr = librosa.load(path, sr=None)
    return y, sr


def plot_waveform(ax, y, sr, title):
    time = np.arange(len(y)) / sr
    ax.plot(time, y, linewidth=0.8)
    ax.set_title(title)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.grid(alpha=0.2)


def plot_mel_spectrogram(ax, y, sr, title):
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=80)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    image = librosa.display.specshow(
        mel_db,
        sr=sr,
        x_axis="time",
        y_axis="mel",
        ax=ax,
    )
    ax.set_title(title)
    ax.figure.colorbar(image, ax=ax, format="%+2.0f dB")


def main():
    original_y, original_sr = load_audio(ORIGINAL_WAV)
    anonymized_y, anonymized_sr = load_audio(ANONYMIZED_WAV)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    plot_waveform(
        axes[0, 0],
        original_y,
        original_sr,
        "Original waveform",
    )
    plot_mel_spectrogram(
        axes[1, 0],
        original_y,
        original_sr,
        "Original mel spectrogram",
    )

    plot_waveform(
        axes[0, 1],
        anonymized_y,
        anonymized_sr,
        "Anonymized waveform",
    )
    plot_mel_spectrogram(
        axes[1, 1],
        anonymized_y,
        anonymized_sr,
        "Anonymized mel spectrogram",
    )

    plt.tight_layout()
    OUTPUT_FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_FIGURE, dpi=150)
    plt.close(fig)

    print(f"original sr: {original_sr}, duration: {len(original_y) / original_sr:.3f} s")
    print(f"anonymized sr: {anonymized_sr}, duration: {len(anonymized_y) / anonymized_sr:.3f} s")
    print(f"figure saved: {OUTPUT_FIGURE}")


if __name__ == "__main__":
    main()
