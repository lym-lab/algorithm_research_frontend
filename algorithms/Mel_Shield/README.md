# MelShield 1.0

MelShield is a robust, key-based, in-generation audio watermarking framework designed for copyright protection and provenance attribution of AI-generated speech. It embeds user-specific binary watermarks into intermediate Mel-spectrograms using perceptually adaptive spread-spectrum modulation before waveform synthesis. MelShield integrates seamlessly with Mel-conditioned speech generation pipelines without requiring vocoder retraining. It preserves high perceptual audio quality while ensuring reliable watermark extraction under common signal distortions, such as compression and additive noise. Watermark verification requires the original Mel-spectrogram and the corresponding secret key, enabling secure, user-specific attribution.

Paper: MelShield: Robust Mel-Domain Audio Watermarking for Provenance Attribution of AI Generated Synthesized Speech (ACISP 2026).
## Setup

Use Python 3.10 or later. From the project folder, install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Use matching versions of PyTorch and torchaudio. Download the [DiffWave model](https://lmnt.com/assets/diffwave/diffwave-ljspeech-22kHz-1000578.pt) and put it in `models/`.

## Run an example

```bash
python -m main.run --input Sample_Audio/LJ001-0001.wav --model models/diffwave-ljspeech-22kHz-1000578.pt --out-dir outputs/example --alpha 0.02 --key 1234 --seed 1234
```

This embeds a 32-bit message, generates the audio, and reads the message back. The terminal shows how many bits were recovered correctly.

Replace `--input` with your own 22,050 Hz WAV file. You can also use a DiffWave Mel `.npy` file with shape `[80, T]` or `[1, 80, T]` and values in `[0, 1]`.

A few options:

- `--alpha` sets the watermark strength. This example uses `0.02`; the default is `0.005`.
- `--key` accepts any non-negative integer. The same key is needed to decode.
- `--bits` lets you supply a binary message. Otherwise, a 32-bit message is generated using `--seed`.
- `--seed` controls message generation and DiffWave sampling, not the watermark key.

## Decode saved audio

Run this from the project folder:

```python
import json
from pathlib import Path
import numpy as np
from main.melshield import mel_shield_decode
from utils.audio import extract_diffwave_mel_from_wav

folder = Path("outputs/example")
meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
clean = np.load(folder / "clean_mel.npy", allow_pickle=False)
detected = extract_diffwave_mel_from_wav(folder / "watermarked.wav")
bits, _ = mel_shield_decode(detected, clean, meta)
print(bits)
```

The key and embedding settings are saved in `metadata.json`.

## Audio samples

`Sample_Audio/` has five LJSpeech recordings. Files ending in `_melshield.wav` are their watermarked versions, generated with `alpha=0.02`, `key=1234`, and `seed=1234`.

## Optional tools

`utils/attackers.py` contains audio attacks. `utils/metrics.py` computes PESQ, STOI, and DNSMOS. See `requirements.txt` for their extra dependencies. MP3 and AAC attacks also need FFmpeg on your PATH.

## Credits and license

DiffWave code comes from [LMNT](https://github.com/lmnt-com/diffwave); the original notices are in [NOTICE](NOTICE). The WavMark adapter uses the external WavMark package. Audio samples come from LJSpeech. Model weights are not part of the source release.

Code is licensed under [Apache 2.0](LICENSE). Third-party packages and datasets keep their own licenses.
