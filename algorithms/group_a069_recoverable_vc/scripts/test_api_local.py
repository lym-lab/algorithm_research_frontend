"""
Automated local integration test for src/service/api.py against
lym-lab/algorithm_research_frontend HTTP contract.
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from fastapi.testclient import TestClient
from src.service.api import app


def main():
    sample_x = r"E:\speech_project\datasets\vctk_wavs\p225\p225_156_mic2.wav"
    client = TestClient(app)

    r_health = client.get("/health")
    print("GET /health ->", r_health.status_code, r_health.json())
    assert r_health.status_code == 200

    params = {
        "mode": "full_pipeline",
        "approach": "emb",
        "eps": 0.5,
        "lam": 0.5,
        "lr": 0.005,
        "n_iters": 100,
        "robust_eot": False,
        "band_aware": False,
    }
    with open(sample_x, "rb") as f:
        r = client.post(
            "/process",
            data={"method_id": "recoverable_vc_defense", "parameters": json.dumps(params)},
            files={"protected_audio": ("p225_156_mic2.wav", f, "audio/wav")},
        )

    print("POST /process ->", r.status_code)
    body = r.json()
    print(json.dumps(body, indent=2, ensure_ascii=False))
    assert r.status_code == 200
    assert "artifacts" in body and len(body["artifacts"]) >= 5

    # Verify every artifact URL is downloadable via GET
    for art in body["artifacts"]:
        url = art["url"]
        res = client.get(url)
        assert res.status_code == 200 and len(res.content) > 0, f"Artifact unreachable: {url}"
        print(f"  OK artifact [{art['kind']}] {art['filename']} ({len(res.content)} bytes)")

    print("ALL API CONTRACT CHECKS PASSED!")


if __name__ == "__main__":
    main()
