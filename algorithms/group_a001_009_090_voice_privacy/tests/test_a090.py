"""a090（Code-Switching Voice Anonymization / GANmulti）插件测试。

默认只跑**不加载大模型**的快测；真实链路（ToucanTTS 191 MB + Vocoder 119 MB +
Whisper-large-v3 3 GB）标了 `slow`，默认被 pytest.ini 的 `-m "not slow"` 剔除：

    .py310\\python.exe -m pytest -q tests                     # 默认：跳过 slow
    .py310\\python.exe -m pytest -q tests/test_a090.py -m slow # 真跑重合成链路
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.core.io import Audio, load_audio  # noqa: E402

REAL_WAV = os.path.join(ROOT, "third_party", "E2E-VGuard", "data", "speakers_database",
                        "librispeech_p1089-134686-0001.wav")
TEXT = "Stuff it into you, his belly counseled him."


# ------------------------------------------------------------------ 快测（默认）
def test_adapter_contract():
    from src.plugins.a090.adapter import A090Adapter

    a = A090Adapter()
    assert a.slug == "a090"
    assert a.sample_rate == 16000
    assert a.supports == {"protect"}          # 重合成型：没有 detect/embed
    assert isinstance(a.title, str) and "a090" in a.title
    assert a.num_sampled >= 1 and a.sim_threshold == pytest.approx(0.7)
    # 没有 load 之前不许碰模型
    assert a.engine is None and a.device is None


def test_engine_paths_and_no_gpu():
    from src.plugins.a090.engine import A090Engine

    e = A090Engine(device="cuda")  # 硬约束：必须被降级成 cpu
    assert e.device == "cpu"
    assert e.vectors_file().name == f"gan_vectors_ecapa_n{e.num_sampled}_s{e.seed}.pt"
    assert str(e.ckpt_a090).endswith(os.path.join("checkpoints", "a090"))


def test_lang_env_switch(monkeypatch):
    """默认 en（论文 VPC 单语 config 就是 lang: en）；E2E_A090_LANG=cs 切到混说模型。"""
    from src.plugins.a090.adapter import A090Adapter

    assert A090Adapter().lang == "en"
    monkeypatch.setenv("E2E_A090_LANG", "cs")
    a = A090Adapter()
    assert a.lang == "cs" and a.cs_languages == ["en", "zh"]


def test_clean_text_keeps_intra_word_apostrophe():
    from src.plugins.a090.engine import clean_text

    assert clean_text('"\'Stuff it into you,\' his belly counseled him.') == \
        "Stuff it into you, his belly counseled him."
    assert clean_text("I don't know, it's 'quoted' here") == "I don't know, it's quoted here"
    assert clean_text("  hello   world  ") == "hello world"


def test_metrics_a090_branch_has_no_waveform_metrics(monkeypatch):
    """a090 是重合成：_metrics 必须返回 None 的 SNR/PESQ/STOI，只给余弦与 WER。"""
    import app.backend.main as main

    class _DummyAdapter:
        def similarity(self, a, b):
            return 0.234

    wav = np.random.default_rng(0).standard_normal(1600).astype(np.float32) * 0.05
    m = main._metrics(Audio(wav, 16000), Audio(wav, 16000), slug="a090",
                      adapter=_DummyAdapter(), ref_text="stuff it into you",
                      hyp_text="stuff into you")
    assert m["snr_db"] is None and m["pesq"] is None and m["stoi"] is None
    assert m["secs_before_after"] == pytest.approx(0.234)
    assert m["wer"] == pytest.approx(1 / 4)   # 删掉一个词 / 4 个参考词
    assert "note" in m


def test_metrics_a001_unchanged():
    """不能把 a001/a009 的指标分支改坏（它们仍要 SNR）。"""
    import app.backend.main as main

    wav = np.random.default_rng(1).standard_normal(16000).astype(np.float32) * 0.05
    m = main._metrics(Audio(wav, 16000), Audio(wav * 0.5, 16000))
    assert m["snr_db"] is not None


# ------------------------------------------------------------------ 慢测（-m slow）
@pytest.mark.slow
def test_protect_real_wav_16k_same_content():
    from src.core.metrics import wer as wer_score
    from src.plugins.a090.adapter import A090Adapter

    assert os.path.exists(REAL_WAV), f"缺测试音频: {REAL_WAV}"
    src = load_audio(REAL_WAV, sr=None)
    ad = A090Adapter()
    out, meta = ad.protect(src, tag="pytest", text=TEXT)

    # 1) 16 kHz、时长在 0.5–2 倍输入之间（重合成允许时长变化，但不许离谱）
    assert out.sr == 16000
    ratio = out.duration / src.duration
    assert 0.5 <= ratio <= 2.0, f"时长比 {ratio:.2f} 越界（{src.duration:.2f}s -> {out.duration:.2f}s）"
    assert np.isfinite(out.wav).all() and np.abs(out.wav).max() > 1e-3

    # 2) meta 契约
    for key in ("elapsed_s", "text", "secs_before_after", "model"):
        assert key in meta, f"meta 缺 {key}"
    assert meta["model"] == "a090" and meta["text"] == TEXT
    # 3) 隐私代理：原音 vs 匿名音的 ECAPA 余弦 < 0.7（论文 sim_threshold）
    assert meta["secs_before_after"] < 0.7, meta["secs_before_after"]

    # 4) 内容保留：Whisper 重新转写输出的 WER 应很低（"同内容"的直接证据）
    hyp = ad.transcribe(out)
    assert wer_score(meta["text"], hyp) <= 0.5, f"WER 过高: {hyp!r}"


@pytest.mark.slow
def test_cs_path_synthesizes_mixed_text():
    """论文的 codeswitching 改动点：lang='cs' 走 AnonCSFastSpeech2（逐词判语言）。"""
    from src.core.io import load_audio
    from src.plugins.a090.engine import A090Engine

    eng = A090Engine(lang="cs", cs_languages=["en", "zh"])
    eng.load()
    assert type(eng.tts.model).__name__ == "AnonCSFastSpeech2"
    emb = eng.embed(load_audio(REAL_WAV, sr=16000).wav)
    wav = eng.synthesize("Hello, this is a test. 你好，这是中文测试。", emb)
    assert len(wav) / 16000 > 0.5 and np.abs(wav).max() > 1e-3

