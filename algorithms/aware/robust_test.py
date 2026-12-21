import subprocess, sys, tempfile
from pathlib import Path
import numpy as np
import librosa
import torch

sys.path.insert(0, str(Path(__file__).parent / "src"))
from aware.utils.models import load
from aware.service import detect_watermark

OUT = Path(__file__).parent / "outputs"
FFMPEG = Path(r"D:\语音识别与合成\Mel_Shield\Mel_shield1.0\MelShield\bin\ffmpeg.exe")

bits = np.array([int(c) for c in "11100100001010101110"], dtype=np.int32)
torch.manual_seed(1234)
embedder, detector = load(name="AWARE")

wm_path = OUT / "aware_watermarked.wav"
sig, sr = librosa.load(str(wm_path), sr=16000, mono=True)
det, conf = detect_watermark(sig.astype(np.float32), sr, detector)
print("reload-seed detect:", "".join(map(str, det)), "ber=%.3f" % np.mean(det != bits), "conf=%.3f" % conf)

# save / load state dict
sd_path = OUT / "aware_detector.pt"
torch.save(detector.detection_net.state_dict(), sd_path)
print("state dict MB=%.1f" % (sd_path.stat().st_size / 1e6))

torch.manual_seed(999)
_, det2 = load(name="AWARE")
det2.detection_net.load_state_dict(torch.load(sd_path, map_location="cpu", weights_only=True))
det2.detection_net.eval()
sig2, sr2 = librosa.load(str(wm_path), sr=16000, mono=True)
out, conf2 = detect_watermark(sig2.astype(np.float32), sr2, det2)
print("state-dict detect:", "".join(map(str, out)), "ber=%.3f" % np.mean(out != bits), "conf=%.3f" % conf2)

# mp3 128k attack
mp3 = OUT / "aware_wm_128.mp3"
subprocess.run([str(FFMPEG), "-y", "-loglevel", "error", "-i", str(wm_path), "-b:a", "128k", str(mp3)], check=True)
mp3_sig, _ = librosa.load(str(mp3), sr=16000, mono=True)
out, conf3 = detect_watermark(mp3_sig.astype(np.float32), 16000, det2)
print("mp3-128 detect:", "".join(map(str, out)), "ber=%.3f" % np.mean(out != bits), "conf=%.3f" % conf3)

# resample 8k round trip
sig8 = librosa.resample(mp3_sig, orig_sr=16000, target_sr=8000)
sig8 = librosa.resample(sig8, orig_sr=8000, target_sr=16000)
out, conf4 = detect_watermark(sig8.astype(np.float32), 16000, det2)
print("resamp-8k detect:", "".join(map(str, out)), "ber=%.3f" % np.mean(out != bits), "conf=%.3f" % conf4)