"""分工 B 对接 A 真实引擎 (backend/watermark/engine.py) 的端到端测试"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from backend.service.attacks import AttackSpec, apply_attack
from backend.service.audio_io import read_stereo_wav, write_stereo_wav
from backend.service.engine_adapter import (
    ServiceError,
    embed_audio,
    extract_audio,
    make_config,
    make_reframe_context,
)
from backend.service.metrics import evaluate_run
from backend.service.runner import run_experiment_suite


def _make_correlated_stereo_audio(duration_s: float = 8.0, sr: int = 44100, seed: int = 7) -> np.ndarray:
    """生成富含宽频成分且左右声道自然相关的合成双声道测试音频（满足 10bps >= 64 帧容量）。"""
    rng = np.random.default_rng(seed)
    n = int(duration_s * sr)
    t = np.arange(n, dtype=np.float64) / sr
    base = (
        0.18 * np.sin(2.0 * np.pi * 220.0 * t)
        + 0.12 * np.sin(2.0 * np.pi * 440.0 * t)
        + 0.08 * np.sin(2.0 * np.pi * 880.0 * t)
        + 0.05 * rng.normal(0.0, 1.0, size=n)
    )
    left = base + 0.015 * rng.normal(0.0, 1.0, size=n)
    right = base + 0.015 * rng.normal(0.0, 1.0, size=n)
    return np.clip(np.column_stack([left, right]), -0.9, 0.9)


def test_real_embed_save_reload_extract_roundtrip(tmp_path: Path) -> None:
    audio = _make_correlated_stereo_audio(duration_s=8.0)
    cfg = make_config(embed_rate_bps=10, t1=0.80, pn_seed=42)

    emb = embed_audio(audio, 44100, "A1B2C3D4", cfg)
    assert emb.ok and emb.audio is not None, emb.message

    marked_wav = tmp_path / "marked.wav"
    write_stereo_wav(marked_wav, emb.audio, 44100, allow_clip=False)
    reloaded, sr = read_stereo_wav(marked_wav)
    assert sr == 44100

    ext = extract_audio(reloaded, sr, cfg)
    assert ext.ok, ext.message
    assert ext.payload_hex == "A1B2C3D4"

    m = evaluate_run("A1B2C3D4", ext, audio, reloaded, seconds=0.5)
    assert m.exact_match is True
    assert m.ber_synced == 0.0
    assert m.sync_success_rate == 1.0


def test_controlled_reframe_after_fourier_resample() -> None:
    audio = _make_correlated_stereo_audio(duration_s=8.0)
    cfg = make_config(embed_rate_bps=10, t1=0.80, pn_seed=42)
    emb = embed_audio(audio, 44100, "A1B2C3D4", cfg)
    assert emb.ok and emb.audio is not None

    atk = apply_attack(emb.audio, 44100, AttackSpec("fourier_resample", {"scale_percent": 90.0}, seed=42))
    ctx = make_reframe_context(original_sample_count=audio.shape[0])
    ext = extract_audio(atk.audio, 44100, cfg, reframe=ctx)
    assert ext.ok, ext.message
    assert ext.payload_hex == "A1B2C3D4"


def test_audio_io_rejects_non_44100(tmp_path: Path) -> None:
    audio = _make_correlated_stereo_audio(duration_s=1.0)
    with pytest.raises(ServiceError) as exc_info:
        write_stereo_wav(tmp_path / "bad.wav", audio, 16000)
    assert exc_info.value.http_status == 415


def test_runner_and_fastapi_real_engine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    wav_path = tmp_path / "host.wav"
    write_stereo_wav(wav_path, _make_correlated_stereo_audio(duration_s=8.0), 44100)

    # 1. runner
    out_dir = tmp_path / "exp"
    summary = run_experiment_suite(
        wav_paths=[wav_path],
        output_dir=out_dir,
        attacks=[
            AttackSpec("none", {}, seed=42),
            AttackSpec("fourier_resample", {"scale_percent": 90.0}, seed=42),
        ],
    )
    assert Path(summary["csv_path"]).exists()
    assert Path(summary["json_path"]).exists()
    assert Path(summary["chart_path"]).exists()

    # 2. FastAPI
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from backend.service import api as api_mod

    monkeypatch.setattr(api_mod, "STORAGE_ROOT", tmp_path / "runtime")
    api_mod.STORAGE_ROOT.mkdir(parents=True, exist_ok=True)
    client = TestClient(api_mod.app)

    with open(wav_path, "rb") as f:
        r_emb = client.post(
            "/process",
            files={"input_audio": ("host.wav", f, "audio/wav")},
            data={
                "method_id": "group_42_audio_watermark",
                "parameters": json.dumps({
                    "operation": "embed",
                    "payload_hex": "A1B2C3D4",
                    "embed_rate_bps": "10",
                    "pn_seed": 42,
                    "t1": 0.8,
                }),
            },
        )
    assert r_emb.status_code == 200, r_emb.text
    artifacts = r_emb.json()["artifacts"]
    dl_path = "/" + artifacts[0]["url"].split("/", 3)[-1]
    marked_bytes = client.get(dl_path).content

    r_ext = client.post(
        "/process",
        files={"input_audio": ("marked.wav", marked_bytes, "audio/wav")},
        data={
            "method_id": "group_42_audio_watermark",
            "parameters": json.dumps({
                "operation": "extract",
                "embed_rate_bps": "10",
                "pn_seed": 42,
                "t1": 0.8,
            }),
        },
    )
    assert r_ext.status_code == 200, r_ext.text
    assert "A1B2C3D4" in r_ext.json()["message"]
