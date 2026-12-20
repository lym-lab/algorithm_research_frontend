import sys, time
from pathlib import Path
import numpy as np
import librosa
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).parent / "src"))
from aware.utils.models import load
from aware.service import embed_watermark, detect_watermark
from aware.metrics.audio import BER, PESQ, STOI

SRC = Path(r"D:\语音识别与合成\Mel_Shield\Mel_shield1.0\MelShield\outputs\example\baseline.wav")
OUT = Path(__file__).parent / "outputs"
OUT.mkdir(exist_ok=True)

signal, sr = librosa.load(str(SRC), sr=16000, mono=True)
print(f"input {SRC.name}: {len(signal)/sr:.2f}s sr={sr}")

torch.manual_seed(1234)
t0 = time.time()
embedder, detector = load(name="AWARE")
print(f"load: {time.time()-t0:.2f}s device={embedder.device} mode={embedder.mode_name}")

rng = np.random.default_rng(1234)
bits = rng.integers(0, 2, size=20, dtype=np.int32)
print("bits:", "".join(map(str, bits)))

t0 = time.time()
wm = embed_watermark(signal, sr, bits, embedder)
t_embed = time.time() - t0
print(f"embed: {t_embed:.1f}s out={len(wm)/sr:.2f}s peak={np.max(np.abs(wm)):.3f}")

sf.write(str(OUT / "aware_watermarked.wav"), wm.astype(np.float32), sr)
sf.write(str(OUT / "aware_original16k.wav"), signal.astype(np.float32), sr)

t0 = time.time()
det, conf = detect_watermark(wm.astype(np.float32), sr, detector)
t_det = time.time() - t0
print(f"detect: {t_det:.2f}s bits={''.join(map(str, det))} conf={conf:.3f}")

ber = BER()(bits, det)
print(f"BER={ber:.4f}")

try:
    print(f"PESQ={PESQ()(wm, signal, sr):.3f}")
except Exception as e:
    print("PESQ failed:", e)
try:
    print(f"STOI={STOI()(wm, signal, sr):.3f}")
except Exception as e:
    print("STOI failed:", e)

# wrong bits sanity: detect on original
det0, conf0 = detect_watermark(signal.astype(np.float32), sr, detector)
print(f"original detect: bits={''.join(map(str, det0))} conf={conf0:.3f} BER_vs_target={BER()(bits, det0):.4f}")

state = detector.detection_net.state_dict()
n = sum(v.numel() for v in state.values())
print(f"detector params={n/1e6:.1f}M")