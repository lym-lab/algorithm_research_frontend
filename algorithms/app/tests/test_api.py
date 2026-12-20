"""API-level tests: adapters are stubbed, so no GPU or model weights are needed."""
import json
import os
import tempfile

os.environ["APP_DATA_DIR"] = tempfile.mkdtemp(prefix="app-test-jobs-")

from fastapi.testclient import TestClient  # noqa: E402

import server  # noqa: E402
from adapters.base import AdapterBusy, AdapterError  # noqa: E402

WAV = b"RIFF" + b"\x00" * 64


def client() -> TestClient:
    return TestClient(server.app)


def _fake_protect(input_path, params, job_dir):
    (job_dir / "original.wav").write_bytes(WAV)
    (job_dir / "watermarked.wav").write_bytes(WAV)
    return {
        "method": "pop",
        "simulated": False,
        "bits_expected": "",
        "bits_decoded": "",
        "bit_errors": None,
        "bit_accuracy": None,
        "metrics": {"pesq": 3.7, "stoi": 0.99, "reference": "原始输入音频"},
        "extra": [
            {"label": "代理重构损失", "value": "0.3100（干净 0.4885，↓36.5%）"},
            {"label": "扰动 L∞", "value": "0.0310"},
        ],
        "elapsed_s": 5.0,
        "duration_s": 9.66,
        "notes": "stub",
    }


def _fake_verify(input_path, job_dir, job_result):
    assert job_result["method"] == "pop"
    return {
        "method": "pop",
        "simulated": False,
        "bits_expected": "",
        "bits_decoded": "",
        "bit_errors": None,
        "bit_accuracy": None,
        "protected": True,
        "extra": [{"label": "判定", "value": "检测到保护扰动"}],
    }


def test_methods_endpoint():
    with client() as c:
        body = c.get("/api/methods").json()
    ids = [m["id"] for m in body["methods"]]
    assert ids == ["melshield", "pop", "aware"]
    assert all(m["status"] == "ready" for m in body["methods"])
    assert all("model_present" in m and "weight_missing" in m for m in body["methods"])
    pop = body["methods"][1]
    assert [f["name"] for f in pop["fields"]] == ["epsilon", "mode", "steps"]


def test_methods_flags_missing_weights(monkeypatch):
    adapter = server.ADAPTERS["pop"]
    monkeypatch.setattr(adapter, "missing_weights", lambda: "缺少 POP 代理权重：X")
    with client() as c:
        body = c.get("/api/methods").json()
        health = c.get("/api/health").json()
    pop = next(m for m in body["methods"] if m["id"] == "pop")
    assert pop["model_present"] is False
    assert pop["weight_missing"].startswith("缺少 POP")
    assert health["missing_weights"]["pop"].startswith("缺少 POP")


def test_protect_and_verify_flow(monkeypatch):
    adapter = server.ADAPTERS["pop"]
    monkeypatch.setattr(adapter, "protect", _fake_protect)
    monkeypatch.setattr(adapter, "verify", _fake_verify)

    with client() as c:
        res = c.post(
            "/api/protect",
            files={"file": ("demo.wav", WAV, "audio/wav")},
            data={"method": "pop", "params": json.dumps({"epsilon": 0.031, "steps": 200})},
        )
        assert res.status_code == 200, res.text
        body = res.json()
        assert body["simulated"] is False
        assert body["job_id"] == body["audio"]["original"].split("/")[3]
        assert c.get(body["audio"]["original"]).status_code == 200
        assert c.get(body["audio"]["watermarked"] + "?download=1").status_code == 200
        assert c.get(f"/api/jobs/{body['job_id']}").json()["job_id"] == body["job_id"]

        ver = c.post(
            "/api/verify",
            files={"file": ("demo.wav", WAV, "audio/wav")},
            data={"job_id": body["job_id"]},
        )
        assert ver.status_code == 200, ver.text
        assert ver.json()["protected"] is True


def test_adapter_error_maps_to_400_and_cleans_up(monkeypatch):
    def boom(input_path, params, job_dir):
        raise AdapterError("音频过短")

    monkeypatch.setattr(server.ADAPTERS["pop"], "protect", boom)
    with client() as c:
        res = c.post(
            "/api/protect",
            files={"file": ("demo.wav", WAV, "audio/wav")},
            data={"method": "pop"},
        )
    assert res.status_code == 400
    assert "音频过短" in res.json()["detail"]


def test_rejects_unsupported_suffix():
    with client() as c:
        res = c.post(
            "/api/protect",
            files={"file": ("notes.txt", b"hello", "text/plain")},
            data={"method": "pop"},
        )
    assert res.status_code == 400


def test_rejects_unknown_method():
    with client() as c:
        res = c.post(
            "/api/protect",
            files={"file": ("demo.wav", WAV, "audio/wav")},
            data={"method": "nope"},
        )
    assert res.status_code == 404


def test_rejects_malformed_job_id():
    with client() as c:
        assert c.get("/api/jobs/not-a-job").status_code == 400
        assert c.get("/api/jobs/0123456789ab").status_code == 404


def test_rejects_oversized_upload():
    big = b"RIFF" + b"\x00" * (server.MAX_BYTES + 10)
    with client() as c:
        res = c.post(
            "/api/protect",
            files={"file": ("big.wav", big, "audio/wav")},
            data={"method": "pop"},
        )
    assert res.status_code == 413


def test_health_reports_device():
    with client() as c:
        body = c.get("/api/health").json()
    assert body["status"] == "ok"
    assert body["model_present"] is server.MODEL_PATH.is_file()


def test_process_contract_flow(monkeypatch):
    captured = {}

    def fake_protect(input_path, params, job_dir):
        captured.update(params=params, filename=input_path.name)
        result = _fake_protect(input_path, params, job_dir)
        result["elapsed_s"] = 1.5
        return result

    monkeypatch.setattr(server.ADAPTERS["pop"], "protect", fake_protect)
    with client() as c:
        res = c.post(
            "/api/process/pop",
            files={"audio": ("demo.wav", WAV, "audio/wav")},
            data={"method_id": "group_xx_pop", "parameters": json.dumps({"epsilon": 0.031, "steps": 200, "mode": "POP"})},
            headers={"Origin": "http://127.0.0.1:5173"},
        )
        assert res.status_code == 200, res.text
        assert res.headers.get("access-control-allow-origin") == "*"
        body = res.json()
        assert body["message"].startswith("POP 处理完成：")
        assert "代理重构损失" in body["message"]
        assert [a["kind"] for a in body["artifacts"]] == ["audio", "json"]
        audio, report = body["artifacts"]
        assert audio["url"].startswith("http://testserver/api/jobs/")
        assert audio["filename"] == "demo_pop_protected.wav"
        assert "添加 POP 保护扰动后的语音" == audio["label"]
        assert captured == {"params": {"epsilon": 0.031, "steps": 200, "mode": "POP"}, "filename": "input.wav"}

        got_audio = c.get(audio["url"])
        assert got_audio.status_code == 200
        assert got_audio.content == WAV
        got_report = c.get(report["url"])
        assert got_report.status_code == 200
        payload = got_report.json()
        assert payload["method"] == "pop" and payload["job_id"]
        assert report["filename"].endswith("_report.json")

        preflight = c.options(
            "/api/process/pop",
            headers={"Origin": "http://127.0.0.1:5173", "Access-Control-Request-Method": "POST"},
        )
        assert preflight.status_code == 200
        assert preflight.headers.get("access-control-allow-origin") == "*"


def test_process_contract_melshield_message(monkeypatch):
    def fake_protect(input_path, params, job_dir):
        (job_dir / "watermarked.wav").write_bytes(WAV)
        return {
            "method": "melshield",
            "simulated": False,
            "bits_expected": "1010",
            "bits_decoded": "1010",
            "bit_errors": 0,
            "bit_accuracy": 1.0,
            "metrics": {"pesq": 3.6, "stoi": 0.96, "reference": "x"},
            "elapsed_s": 5.0,
            "duration_s": 9.66,
        }

    monkeypatch.setattr(server.ADAPTERS["melshield"], "protect", fake_protect)
    with client() as c:
        res = c.post(
            "/api/process/melshield",
            files={"audio": ("voice.wav", WAV, "audio/wav")},
            data={"method_id": "group_xx_melshield"},
        )
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["artifacts"][0]["label"] == "添加 MelShield 水印后的语音"
    assert "比特错误 0/4" in body["message"] and "PESQ 3.6" in body["message"]


def test_process_contract_errors(monkeypatch):
    with client() as c:
        missing = c.post("/api/process/pop", data={"method_id": "group_xx_pop"})
        assert missing.status_code == 400 and "audio" in missing.json()["error"]

        bad_json = c.post("/api/process/pop", files={"audio": ("demo.wav", WAV, "audio/wav")}, data={"parameters": "[1,2]"})
        assert bad_json.status_code == 400 and "parameters" in bad_json.json()["error"]

        unknown = c.post("/api/process/nope", files={"audio": ("demo.wav", WAV, "audio/wav")})
        assert unknown.status_code == 404 and "error" in unknown.json()

        mismatch = c.post(
            "/api/process/pop",
            files={"audio": ("demo.wav", WAV, "audio/wav")},
            data={"method_id": "group_xx_aware"},
        )
        assert mismatch.status_code == 400 and "method_id" in mismatch.json()["error"]

        suffix = c.post("/api/process/pop", files={"audio": ("notes.txt", b"hello", "text/plain")})
        assert suffix.status_code == 400 and "error" in suffix.json()

        big = c.post(
            "/api/process/pop",
            files={"audio": ("big.wav", b"RIFF" + b"\x00" * (server.MAX_BYTES + 10), "audio/wav")},
        )
        assert big.status_code == 413 and "error" in big.json()

        def boom(input_path, params, job_dir):
            raise AdapterError("音频过短，至少 0.5 秒")

        monkeypatch.setattr(server.ADAPTERS["pop"], "protect", boom)
        failed = c.post("/api/process/pop", files={"audio": ("demo.wav", WAV, "audio/wav")})
        assert failed.status_code == 400 and "音频过短" in failed.json()["error"]

        def busy(input_path, params, job_dir):
            raise AdapterBusy("推理队列繁忙，请稍后重试")

        monkeypatch.setattr(server.ADAPTERS["pop"], "protect", busy)
        got_busy = c.post("/api/process/pop", files={"audio": ("demo.wav", WAV, "audio/wav")})
        assert got_busy.status_code == 503 and "繁忙" in got_busy.json()["error"]