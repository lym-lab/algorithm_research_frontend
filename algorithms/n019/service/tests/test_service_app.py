from __future__ import annotations

import io
import math
import struct
import wave
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from n019_service.app import create_app
from n019_service.backend import InferenceResult
from n019_service.config import (
    CODEBOOK_SHA256,
    TARGET_BANK_SHA256,
    VOCODER_SHA256,
    ServiceConfig,
)


class FakeEngine:
    def metadata(self) -> dict[str, Any]:
        return {
            "service": "fake",
            "assets_sha256": {"fake": "0" * 64},
        }

    def process(
        self,
        *,
        input_path: Path,
        output_path: Path,
        method_id: str,
        seed: int,
        input_sha256: str,
        scenario: str,
    ) -> InferenceResult:
        assert input_path.is_file()
        assert len(input_sha256) == 64
        assert method_id == "n019"
        assert scenario == "DU-orig-nt"
        assert seed == 42
        output_path.write_bytes(_wav_bytes(seconds=1.0, frequency=220.0))
        return InferenceResult(
            target_speaker="target-speaker",
            hubert_frames=50,
            collapsed_units=25,
            output_duration_seconds=1.0,
            device="cpu",
            generator_step=96000,
        )

    def close(self) -> None:
        return None


def test_health_and_real_multipart_flow(tmp_path: Path) -> None:
    app = create_app(engine=FakeEngine(), config=_config(tmp_path))
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.json()["model"]["scenarios"] == ["DU-orig-nt"]
        assert health.status_code == 200
        assert health.json()["ready"] is True

        response = client.post(
            "/process",
            files={
                "input_file": (
                    "sample.wav",
                    _wav_bytes(seconds=1.0, frequency=440.0),
                    "audio/wav",
                )
            },
            data={
                "method_id": "n019",
                "parameters": '{"seed":42}',
            },
        )
        assert response.status_code == 200
        artifacts = response.json()["artifacts"]
        assert [item["kind"] for item in artifacts] == ["audio", "json"]

        audio = client.get(artifacts[0]["url"])
        report = client.get(artifacts[1]["url"])
        assert audio.status_code == 200
        assert audio.content[:4] == b"RIFF"
        assert report.status_code == 200
        payload = report.json()
        assert payload["model_version"] == "nt_vocoder.pt"
        assert payload["scenario"] == "DU-orig-nt"
        assert payload["inference"]["candidate_reranking"] is False
        assert payload["inference"]["duration_mode"] == "orig"
        assert payload["output"]["sha256"]


def test_rejects_wrong_method_and_unknown_parameters(tmp_path: Path) -> None:
    app = create_app(engine=FakeEngine(), config=_config(tmp_path))
    with TestClient(app) as client:
        wrong_method = client.post(
            "/process",
            files={
                "input_file": (
                    "sample.wav",
                    _wav_bytes(seconds=1.0, frequency=440.0),
                    "audio/wav",
                )
            },
            data={
                "method_id": "another_method",
                "parameters": '{"seed":42}',
            },
        )
        assert wrong_method.status_code == 422
        assert "error" in wrong_method.json()

        bad_parameter = client.post(
            "/process",
            files={
                "input_file": (
                    "sample.wav",
                    _wav_bytes(seconds=1.0, frequency=440.0),
                    "audio/wav",
                )
            },
            data={
                "method_id": "n019",
                "parameters": '{"unexpected":42}',
            },
        )
        assert bad_parameter.status_code == 422
        assert "error" in bad_parameter.json()


def _config(tmp_path: Path) -> ServiceConfig:
    return ServiceConfig(
        method_id="n019",
        scenario="DU-orig-nt",
        device="cpu",
        hubert_model=tmp_path / "hubert",
        codebook=tmp_path / "codebook.npz",
        vocoder=tmp_path / "vocoder.pt",
        target_bank=tmp_path / "targets.npz",
        results_dir=tmp_path / "results",
        max_upload_bytes=20 * 1024 * 1024,
        min_duration_seconds=1.0,
        max_duration_seconds=30.0,
        result_ttl_seconds=3600,
        target_seed=42,
        public_base_url="https://service.example",
        vocoder_sha256=VOCODER_SHA256,
        codebook_sha256=CODEBOOK_SHA256,
        target_bank_sha256=TARGET_BANK_SHA256,
        hubert_sha256=None,
    )


def _wav_bytes(*, seconds: float, frequency: float) -> bytes:
    sample_rate = 16_000
    samples = int(sample_rate * seconds)
    payload = io.BytesIO()
    with wave.open(payload, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        frames = bytearray()
        for index in range(samples):
            value = int(
                0.25
                * 32767
                * math.sin(2.0 * math.pi * frequency * index / sample_rate)
            )
            frames.extend(struct.pack("<h", value))
        handle.writeframes(bytes(frames))
    return payload.getvalue()


def test_legacy_rejects_other_scenarios_before_inference(tmp_path: Path) -> None:
    with TestClient(create_app(engine=FakeEngine(), config=_config(tmp_path))) as client:
        for params in ('{"scenario":"DU-nt-ecapa"}', '{"scenario":null}', '{"scenario":[]}'):
            response = client.post(
                "/process",
                files={"input_file": ("sample.wav", b"unused", "audio/wav")},
                data={"method_id": "n019", "parameters": params},
            )
            assert response.status_code == 422
            assert "scenario" in response.json()["error"] or "模型" in response.json()["error"]
        assert not list((tmp_path / "results").iterdir())
