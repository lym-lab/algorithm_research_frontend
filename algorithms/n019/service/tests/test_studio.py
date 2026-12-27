import hashlib
import base64
import io
import json
import os
import wave
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from n019_service.app import create_app
from n019_service.config import ServiceConfig


@pytest.mark.skipif(not os.getenv("N019_DU_ASSETS"), reason="requires DU assets")
def test_studio_scenarios(tmp_path: Path) -> None:
    samples = Path(__file__).resolve().parents[4] / "public/samples/n019"
    source = (samples / "input.wav").read_bytes()
    studio = json.loads((samples / "studio.json").read_text())
    config = replace(ServiceConfig.from_env(), results_dir=tmp_path, public_base_url="")
    expected = {f"DU-{r}-{v}" for r in ("orig", "pred", "nt", "ecapa") for v in ("nt", "ecapa")}
    with TestClient(create_app(config=config)) as client:
        model = client.get("/health").json()["model"]
        assert set(model["scenarios"]) == expected
        assert model["assets_sha256"] == studio["model"]
        rows = studio["outputs"] + studio["enhanced"]
        assert len(rows) == 32
        assert {row["scenario"] for row in rows} == expected
        for row in rows:
            scenario = row["scenario"]
            seed, k = row["seed"], row.get("candidates", 1)
            suffix = f"-k{k}" if k > 1 else ""
            _, rhythm, voice = scenario.split("-")
            response = client.post(
                "/process?preview=1",
                files={"input_file": ("input.wav", source, "audio/wav")},
                data={
                    "method_id": config.method_id,
                    "parameters": json.dumps({"scenario": scenario, "seed": seed, "candidates": k}),
                },
            )
            assert response.status_code == 200, response.text
            audio, report = [client.get(a["url"]) for a in response.json()["artifacts"]]
            assert audio.status_code == report.status_code == 200
            data = report.json()
            preview = response.json()["preview"]
            assert preview["report"] == data
            assert base64.b64decode(preview["wav"]) == audio.content
            assert data["scenario"] == scenario
            assert data["seed"] == seed
            assert data["selection"] == row["selection"]
            assert data["target_speaker"] == row["target_speaker"]
            assert data["input"]["sha256"] == studio["input"]
            assert data["model_version"] == f"{voice}_vocoder.pt"
            assert data["inference"]["duration_mode"] == rhythm
            assert data["inference"]["voice_mode"] == voice
            with wave.open(io.BytesIO(audio.content)) as wav:
                assert wav.getframerate() == 16000
                seconds = wav.getnframes() / wav.getframerate()
            assert seconds == data["output"]["duration_seconds"] == row["output_duration_seconds"]
            assert hashlib.sha256(audio.content).hexdigest() == data["output"]["sha256"]
            reference = (samples / f"{scenario}-{seed}{suffix}.wav").read_bytes()
            assert hashlib.sha256(reference).hexdigest() == row["sha256"]
            # 不同线程数可能造成不足一个量化单位的误差。
            with wave.open(io.BytesIO(reference)) as ref, wave.open(io.BytesIO(audio.content)) as out:
                assert ref.getparams() == out.getparams()
                assert out.getsampwidth() == 2
                frames = out.getnframes()
                actual = np.frombuffer(out.readframes(frames), dtype="<i2").astype(np.int32)
                baseline = np.frombuffer(ref.readframes(frames), dtype="<i2")
                error = np.abs(actual - baseline)
                print(scenario, seconds, error.max(), error.mean())
                assert np.mean(np.square(error, dtype=np.float64)) < 0.25, scenario
