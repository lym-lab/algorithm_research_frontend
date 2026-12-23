"""Check the running local submission against the public VCTK clip. No credentials or new uploads from users."""
import json
from pathlib import Path

import httpx

METHOD = "group_a073_maskmark"
ROOT = Path(__file__).resolve().parents[1]
SAMPLE = f"/samples/{METHOD}/input.wav"


def process(client, data, mode, key=0, threshold=0.73):
    params = dict(mode=mode, key_id=key, threshold=threshold, attack_type="none")
    response = client.post("/process", files={"audio": ("clip.wav", data, "audio/wav")},
                           data={"method_id": METHOD, "parameters": json.dumps(params)})
    response.raise_for_status()
    files = {}
    for item in response.json()["artifacts"]:
        assert item["url"].startswith("/files/"), item["url"]
        files[item["filename"]] = client.get(item["url"]).raise_for_status().content
    assert set(files) == {"report.json", "analysis.png", "output.wav"}
    assert files["output.wav"][8:12] == b"WAVE" and files["analysis.png"].startswith(b"\x89PNG")
    report = json.loads(files["report.json"])
    assert report["checkpoint_loaded"] and all(report[k] == v for k, v in params.items())
    return files["output.wav"], report


def main():
    with httpx.Client(base_url="http://127.0.0.1:8000", timeout=120, trust_env=False) as client:
        status = client.get("/health").raise_for_status().json()
        assert status["method_id"] == METHOD and status["checkpoint_loaded"], status
        assert status["calibrated_threshold"] == 371 / 512, "Expected step 20000"
        assert len(client.get("/studio/transforms").raise_for_status().json()["conditions"]) == 18
        client.get(f"/samples/{METHOD}/studio/index.html").raise_for_status()
        original = client.get(SAMPLE).raise_for_status().content
        assert original == (ROOT / "public" / SAMPLE.lstrip("/")).read_bytes()
        marked, clean = process(client, original, "embed_and_verify")
        _, negative = process(client, original, "detect")
        assert clean["detected"] and not negative["detected"] and marked != original
        output = {"health": status, "clean": clean["score"], "unmarked": negative["score"]}
        for name in ("mp3", "highpass"):
            audio = client.post("/studio/transform", files={"audio": ("clip.wav", marked, "audio/wav")},
                                data={"mode": "experiment", "condition": name}).raise_for_status()
            assert json.loads(audio.headers["X-MaskMark-Plan"])["applied"] == [name]
            assert audio.content[8:12] == b"WAVE" and audio.content != marked
            marked = audio.content
            _, detected = process(client, marked, "detect")
            output["after_" + name] = detected["score"]
            if name == "mp3":
                assert detected["detected"], "Check the checkpoint and FFmpeg version"
        print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
