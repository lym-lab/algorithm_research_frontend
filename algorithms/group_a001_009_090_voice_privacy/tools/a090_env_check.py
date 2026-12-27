"""a090 环境自检：只验证"模型能加载 + 能合成一段语音"，不需要任何语料。

用法（在 a090 venv 里）：
    /opt/e2e-a090-venv/bin/python tools/a090_env_check.py
"""
import os
import sys

ROOT = "/opt/e2e-repro"
REPO = os.path.join(ROOT, "third_party", "speaker-anonymization")
sys.path.insert(0, REPO)
sys.path.insert(0, ROOT)
os.chdir(REPO)
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402

MODELS = os.path.join(REPO, "models")
print("loading ImsTTS ...", flush=True)
from anonymization.modules.tts.ims_tts import ImsTTS  # noqa: E402

tts = ImsTTS(
    hifigan_path=os.path.join(MODELS, "Vocoder.pt"),
    fastspeech_path=os.path.join(MODELS, "ToucanTTS_Meta.pt"),
    device="cpu",
    embedding_path=os.path.join(MODELS, "spkrec-ecapa-voxceleb"),
    output_sr=16000,
    lang="en",
)
print("ImsTTS loaded", flush=True)

from speechbrain.inference.speaker import EncoderClassifier  # noqa: E402

spk = EncoderClassifier.from_hparams(
    source=os.path.join(MODELS, "spkrec-ecapa-voxceleb"),
    savedir=os.path.join(MODELS, "spkrec-ecapa-voxceleb"),
    run_opts={"device": "cpu"},
)
from src.core.io import load_audio  # noqa: E402

a = load_audio(os.path.join(ROOT, "data/src/LibriSpeech/test-clean/4446/2271/4446-2271-0000.flac"), sr=16000)
with torch.no_grad():
    emb = spk.encode_batch(torch.from_numpy(a.wav).float().unsqueeze(0)).squeeze(0).squeeze(0)
print("embedding", tuple(emb.shape), flush=True)

out = tts.read_text("this is a smoke test of the toucan speech synthesis system", emb,
                    text_is_phones=False)
if out is None:
    print("SYNTH FAILED")
    sys.exit(1)
out = np.asarray(out, dtype=np.float32).reshape(-1)
print("synthesized", round(len(out) / 16000, 3), "s", flush=True)
os.makedirs(os.path.join(ROOT, "results", "a090"), exist_ok=True)
p = os.path.join(ROOT, "results", "a090", "smoke_anon.wav")
sf.write(p, out, 16000)
print("->", p)
