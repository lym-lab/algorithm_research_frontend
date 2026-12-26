"""FastAPI 后端接口测试（严格对齐 lym-lab/algorithm_research_frontend 契约）。"""
from __future__ import annotations

import io
import json
import os
import sys

import numpy as np
import pytest
import soundfile as sf
from starlette.datastructures import FormData, Headers, URL, UploadFile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from app.backend import main as web_main  # noqa: E402
from src.core.io import Audio  # noqa: E402


def _run_coro(coro):
    """无 socket 轻量协程执行器（兼容受限沙箱环境，不依赖 Proactor/Selector socketpair）。"""
    try:
        while True:
            coro.send(None)
    except StopIteration as stop:
        return stop.value


def _make_wav_bytes(sr: int = 16000, dur: float = 0.6) -> bytes:
    t = np.linspace(0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
    wav = 0.15 * np.sin(2 * np.pi * 440.0 * t).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, wav, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


class _DummyA009Adapter:
    sample_rate = 16000
    device = "cpu"
    noise = (None, None)
    fit_meta = {}

    class _Cfg:
        enkidu_align = "paper_plus"

    cfg = _Cfg()

    def fingerprint(self) -> str:
        return "dummy-a009-fp"

    def protect(self, audio: Audio, tag: str = "", **kw):
        pert = np.clip(audio.wav + 0.01 * np.sin(np.arange(len(audio.wav), dtype=np.float32)), -1.0, 1.0)
        return Audio(pert.astype(np.float32), audio.sr), {
            "align": self.cfg.enkidu_align,
            "noise_level": kw.get("noise_level", 0.4),
            "elapsed_s": 0.002,
            "rtc": 0.0033,
        }


class _FakeRequest:
    def __init__(self, form_items: list[tuple[str, object]], base_url: str = "http://testserver/", headers: dict | None = None):
        self._form = FormData(form_items)
        self.base_url = URL(base_url)
        self.headers = Headers(headers or {})

    async def form(self):
        return self._form


@pytest.fixture()
def patched_backend(monkeypatch, tmp_path):
    dummy = _DummyA009Adapter()
    monkeypatch.setattr(web_main, "WORK", str(tmp_path))
    monkeypatch.setattr(web_main, "_ensure_adapter_loaded", lambda slug: dummy)
    monkeypatch.setattr(web_main, "_a009_ready", lambda ad, align="paper": True)
    monkeypatch.setattr(web_main, "_ecapa_sim", lambda a, b: 0.1825)

    async def _direct_pool(fn, *args, **kwargs):
        return fn(*args, **kwargs)

    monkeypatch.setattr(web_main, "run_in_threadpool", _direct_pool)
    monkeypatch.setitem(web_main.STATE["ready"], "a009", True)
    monkeypatch.setitem(web_main.STATE["adapters"], "a009", dummy)
    monkeypatch.setitem(web_main.STATE, "env", {"git_sha": "testsha"})
    return tmp_path


def test_routes_registered_and_metadata(patched_backend):
    paths = {getattr(r, "path", None) for r in web_main.app.routes}
    assert "/api/process" in paths
    assert "/process" in paths
    assert "/api/protect" in paths
    assert "/health" in paths

    h = web_main.health()
    assert h["status"] == "ok"
    assert len(h["models"]) == 4

    slugs = {m["slug"] for m in web_main.models()}
    assert {"a009_plus", "a009", "a001", "a090"} <= slugs

    assert any(x["kind"] == "sg_denoise" for x in web_main.attacks())

    summary = web_main.results_summary()
    assert summary["a001"]["slug"] == "a001"
    assert summary["a009"]["slug"] == "a009"
    assert summary["a090"]["slug"] == "a090"


def test_official_process_protocol_enkidu_plus_with_attack(patched_backend):
    wav_bytes = _make_wav_bytes()
    upload = UploadFile(file=io.BytesIO(wav_bytes), filename="demo.wav")
    req = _FakeRequest(
        [
            ("method_id", "group_12_enkidu_plus"),
            ("parameters", json.dumps({"noise_level": 0.4, "attack": "sg_denoise"})),
            ("audio", upload),
        ],
    )
    resp = _run_coro(web_main.official_process(req))
    assert resp.status_code == 200
    j = json.loads(resp.body.decode("utf-8"))

    assert j["status"] == "ok"
    assert j["method_id"] == "group_12_enkidu_plus"
    assert j["slug"] == "a009_plus"
    assert "ECAPA" in j["message"]
    assert j["metrics"]["asv_rejected"] is True
    assert j["attack"]["kind"] == "sg_denoise"

    kinds = [a["kind"] for a in j["artifacts"]]
    assert kinds == ["audio", "audio", "audio", "json"]
    for art in j["artifacts"]:
        assert art["label"]
        assert art["filename"]
        # 相对地址 /files/...，由官方前端 safeUrl(url, endpoint) 按接口地址解析
        assert art["url"].startswith("/files/")
        disk_file = patched_backend / art["filename"]
        assert disk_file.exists() and disk_file.stat().st_size > 0


def test_official_process_group_ids_and_error_json(patched_backend):
    wav_bytes = _make_wav_bytes()

    # 1) 验证官方推荐的 group_XX_ 前缀 ID 映射（纯小写字母+数字+下划线）
    assert web_main._resolve_method_id("group_12_e2e_vguard")[0] == "a001"
    assert web_main._resolve_method_id("group_12_enkidu")[0] == "a009"
    assert web_main._resolve_method_id("group_12_enkidu_plus")[0] == "a009_plus"
    assert web_main._resolve_method_id("group_12_cs_voice_anon")[0] == "a090"
    slug, defaults = web_main._resolve_method_id("group_12_cs_guard_anon")
    assert slug == "a090" and defaults["cs_enhance"] is True

    # 2) 非法 JSON parameters -> HTTP 400 且返回 {"error": "..."}（官方前端读取 detail.error）
    resp_bad = _run_coro(
        web_main.official_process(
            _FakeRequest(
                [
                    ("method_id", "a009"),
                    ("parameters", "{not-json"),
                    ("audio", UploadFile(file=io.BytesIO(wav_bytes), filename="sample.wav")),
                ]
            )
        )
    )
    assert resp_bad.status_code == 400
    assert isinstance(json.loads(resp_bad.body)["error"], str)

    # 3) 缺少文件 -> HTTP 400 + {"error": "..."}
    resp_no_file = _run_coro(
        web_main.official_process(_FakeRequest([("method_id", "a009"), ("parameters", "{}")]))
    )
    assert resp_no_file.status_code == 400
    assert "音频" in json.loads(resp_no_file.body)["error"]

    # 4) 未知 method_id -> HTTP 400 + {"error": "..."}
    resp_bad_m = _run_coro(
        web_main.official_process(
            _FakeRequest(
                [
                    ("method_id", "nonexistent_algo"),
                    ("audio", UploadFile(file=io.BytesIO(wav_bytes), filename="sample.wav")),
                ]
            )
        )
    )
    assert resp_bad_m.status_code == 400
    assert "nonexistent_algo" in json.loads(resp_bad_m.body)["error"]

    # 5) a001 步数越界 (<10 或 >500) -> HTTP 400 + {"error": "..."}
    for bad_ep in (5, 800):
        resp_ep = _run_coro(
            web_main.official_process(
                _FakeRequest(
                    [
                        ("method_id", "group_12_e2e_vguard"),
                        ("parameters", json.dumps({"epochs": bad_ep})),
                        ("audio", UploadFile(file=io.BytesIO(wav_bytes), filename="sample.wav")),
                    ]
                )
            )
        )
        assert resp_ep.status_code == 400
        assert "10–500" in json.loads(resp_ep.body)["error"]
