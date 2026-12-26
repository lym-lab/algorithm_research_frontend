"""回归测试：锁住这一轮"补齐代码侧"修掉的坑（每条对应一个真实的失败模式）。"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.core.config import CONFIG  # noqa: E402
from tools import parity_check  # noqa: E402
from tools.build_split import speaker_of  # noqa: E402
from tools.evaluate import _clean, _verify_manifest  # noqa: E402


def test_clean_rejects_inf_not_just_nan():
    """SNR 可以是 ±inf；写进 JSON 会变成非法的 Infinity（前端 JSON.parse 直接失败）。"""
    assert _clean(float("inf")) is None
    assert _clean(float("-inf")) is None
    assert _clean(float("nan")) is None
    assert _clean(1.23456) == 1.2346


def test_speaker_of_handles_both_libri_namings():
    assert speaker_of("1089_134686_000001_000001.wav") == "1089"       # LibriTTS
    assert speaker_of("1089-134686-0001.flac") == "1089"                # LibriSpeech
    assert speaker_of("librispeech_p1089-134686-0001.wav") == "1089"    # 仓库样例


def test_manifest_verify_detects_tampering(tmp_path):
    """manifest 的 sha256 以前只记录不校验；改了音频也照样跑。"""
    wav = tmp_path / "a.wav"
    from src.core.io import save_audio, sha256_file
    from src.core.io import Audio

    save_audio(str(wav), Audio(wav=np.zeros(1600, dtype=np.float32), sr=16000))
    row = {"path": str(wav), "sha256": sha256_file(str(wav))}
    assert _verify_manifest([row]) == []

    row_bad = {"path": str(wav), "sha256": "0" * 64}
    assert _verify_manifest([row_bad]) == [f"{wav}: sha256 mismatch"]

    missing = {"path": str(tmp_path / "nope.wav"), "sha256": "0" * 64}
    assert _verify_manifest([missing])[0].endswith("missing")


def test_parity_latest_run_skips_incomplete_runs(tmp_path, monkeypatch):
    """失败中断的 run 只有 cmd/config/env；以前会被选中，让 make parity 直接 exit 2。"""
    runs = tmp_path / "results" / "runs"
    bad = runs / "2026-01-01T00-00-00_abc_a001_paper_table_bad"
    good = runs / "2026-01-02T00-00-00_abc_a001_paper_table_good"
    for d in (bad, good):
        d.mkdir(parents=True)
    (bad / "cmd.txt").write_text("x", encoding="utf-8")
    (good / "metrics.json").write_text(json.dumps({"exp": "paper_table"}), encoding="utf-8")
    monkeypatch.setattr(parity_check, "ROOT", str(tmp_path))

    assert parity_check.latest_run("a001", "paper_table") == str(good)
    assert parity_check.latest_run("a001", "matrix") is None


def test_a009_full_coverage_switch_exists():
    assert CONFIG.enkidu_full_coverage is True
    assert CONFIG.enkidu_frame_length == 120
    assert CONFIG.enkidu_noise_level == 0.4


@pytest.mark.parametrize("sr", [16000])
def test_snr_inf_on_identical(sr):
    from src.core.metrics import snr_db

    x = np.random.default_rng(0).standard_normal(sr).astype(np.float32) * 0.1
    assert np.isinf(snr_db(x, x))
    assert _clean(snr_db(x, x)) is None
