"""a090 模型加载自检：GAN 嵌入生成 + (可选) Whisper-large-v3 HF 转写。

用法（a090 venv）：
    /opt/e2e-a090-venv/bin/python tools/a090_models_check.py
"""
import os
import sys

ROOT = "/opt/e2e-repro"
REPO = os.path.join(ROOT, "third_party", "speaker-anonymization")
sys.path.insert(0, REPO)
sys.path.insert(0, ROOT)
os.chdir(REPO)
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch  # noqa: E402

MODELS = os.path.join(REPO, "models")

print("== GAN ==", flush=True)
from anonymization.modules.speaker_embeddings.anonymization.utils.WGAN.embeddings_generator import (  # noqa: E402
    EmbeddingsGenerator,
)

gen = EmbeddingsGenerator(os.path.join(MODELS, "embedding_gan.pt"), device="cpu")
vecs = gen.generate_embeddings(n=3)
print("generated", tuple(vecs.shape), "mean|v|", round(float(vecs.abs().mean()), 4))

print("== Whisper-large-v3 (HF) ==", flush=True)
whisper_dir = os.path.join(MODELS, "whisper-large-v3")
if not os.path.exists(os.path.join(whisper_dir, "config.json")):
    print("whisper-large-v3 未就绪（缺 config.json）")
else:
    from transformers import WhisperForConditionalGeneration, WhisperProcessor  # noqa: E402

    proc = WhisperProcessor.from_pretrained(whisper_dir, local_files_only=True)
    model = WhisperForConditionalGeneration.from_pretrained(whisper_dir, local_files_only=True)
    import soundfile as sf  # noqa: E402

    wav, sr = sf.read(os.path.join(ROOT, "results/a090/smoke_anon.wav"), dtype="float32")
    assert sr == 16000
    feats = proc(wav, sampling_rate=16000, return_tensors="pt").input_features
    with torch.no_grad():
        ids = model.generate(feats, language="en", max_new_tokens=64)
    print("transcript:", proc.batch_decode(ids, skip_special_tokens=True)[0])
