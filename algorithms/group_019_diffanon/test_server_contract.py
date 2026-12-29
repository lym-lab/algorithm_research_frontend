"""HTTP contract tests that do not require PyTorch or model checkpoints."""

from __future__ import annotations

import io
import json
import sys
import wave
from pathlib import Path

from fastapi.testclient import TestClient


ALGORITHM_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ALGORITHM_ROOT))
import server  # noqa: E402


def wav_bytes() -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\x00\x00" * 1600)
    return buffer.getvalue()


def test_process_returns_downloadable_audio_and_report(tmp_path, monkeypatch):
    output_root = tmp_path / "outputs"
    output_root.mkdir()
    monkeypatch.setattr(server, "OUTPUT_ROOT", output_root)
    monkeypatch.setattr(
        server,
        "model_status",
        lambda: {
            "ready": True,
            "model_dir": str(tmp_path / "models"),
            "version": "test-model",
            "missing": [],
            "invalid": [],
        },
    )

    def fake_inference(source, output, parameters):
        assert source.read_bytes()[:4] == b"RIFF"
        assert parameters == {"prosody_guidance": 0.5, "steps": 8, "seed": 23}
        output.write_bytes(wav_bytes())
        return "mock inference completed"

    monkeypatch.setattr(server, "_run_inference", fake_inference)
    client = TestClient(server.app)
    response = client.post(
        "/process",
        files={"audio": ("source.wav", wav_bytes(), "audio/wav")},
        data={
            "method_id": server.METHOD_ID,
            "parameters": json.dumps({"prosody_guidance": 0.5, "steps": 8, "seed": 23}),
        },
    )
    assert response.status_code == 200, response.text
    artifacts = response.json()["artifacts"]
    assert [item["kind"] for item in artifacts] == ["audio", "json"]
    audio = client.get(artifacts[0]["url"])
    report = client.get(artifacts[1]["url"])
    assert audio.status_code == 200 and audio.content[:4] == b"RIFF"
    assert report.status_code == 200
    assert report.json()["parameters"]["steps"] == 8
    assert report.json()["model_version"] == "test-model"


def test_process_rejects_invalid_method_parameters():
    client = TestClient(server.app)
    response = client.post(
        "/process",
        files={"audio": ("source.wav", wav_bytes(), "audio/wav")},
        data={
            "method_id": server.METHOD_ID,
            "parameters": json.dumps({"steps": 3}),
        },
    )
    assert response.status_code == 422
    assert "steps" in response.json()["error"]
