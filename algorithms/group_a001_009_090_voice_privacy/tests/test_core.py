"""核心工具的单测（不依赖 GPU / 权重，秒级）。"""
from __future__ import annotations

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.core import attacks as atk  # noqa: E402
from src.core.config import Config  # noqa: E402
from src.core.io import Audio, read_manifest, write_manifest  # noqa: E402
from src.core.metrics import normalize_text, snr_db, wer  # noqa: E402
from src.core.seeds import seed_everything, stable_seed  # noqa: E402


def test_stable_seed_is_stable():
    assert stable_seed("a", "b") == stable_seed("a", "b")
    assert stable_seed("a", "b") != stable_seed("a", "c")
    assert 0 <= stable_seed("x") < 2**32


def test_seed_everything_repeatable():
    import random

    import torch

    s1 = seed_everything("t", "1")
    a = (random.random(), float(np.random.rand()), float(torch.rand(1)))
    s2 = seed_everything("t", "1")
    b = (random.random(), float(np.random.rand()), float(torch.rand(1)))
    assert s1 == s2 and a == b


def test_snr_identical_is_inf():
    x = np.random.default_rng(0).standard_normal(1000).astype(np.float32) * 0.1
    assert snr_db(x, x) == float("inf")


def test_snr_known_value():
    x = np.ones(1000, dtype=np.float32) * 0.1
    noise = np.full(1000, 0.01, dtype=np.float32)
    # 信号功率 / 噪声功率 = (0.1^2)/(0.01^2) = 100 -> 20 dB
    assert abs(snr_db(x, x + noise) - 20.0) < 0.01


def test_wer_basic():
    assert wer("a b c", "a b c") == 0.0
    assert wer("a b c", "a b") == 1 / 3
    assert wer("a b c", "a x c") == 1 / 3
    assert wer("", "") == 0.0


def test_normalize_text():
    assert normalize_text("Hello,  World!") == "hello world"


def test_attack_registry_and_noop():
    assert "none" in atk.REGISTRY
    a = Audio(wav=np.zeros(1600, dtype=np.float32), sr=16000)
    out = atk.apply_attack(a, "none")
    assert out.sr == a.sr and len(out.wav) == len(a.wav)
    descs = atk.list_attacks()
    assert all({"kind", "desc"} <= set(d) for d in descs)


def test_gain_attack():
    a = Audio(wav=np.full(100, 0.5, dtype=np.float32), sr=16000)
    out = atk.apply_attack(a, "gain_-6db")
    assert abs(float(out.wav[0]) - 0.5 * 10 ** (-6 / 20)) < 1e-5


def test_config_epsilon():
    c = Config()
    assert abs(c.epsilon() - 8 / 255) < 1e-12
    assert len(c.hash()) == 12


def test_manifest_sorted_and_roundtrip(tmp_path):
    p = str(tmp_path / "m.jsonl")
    write_manifest(p, [{"path": "b.wav"}, {"path": "a.wav"}])
    rows = read_manifest(p)
    assert [r["path"] for r in rows] == ["a.wav", "b.wav"]
