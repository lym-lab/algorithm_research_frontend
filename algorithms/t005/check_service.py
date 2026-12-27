import json
from pathlib import Path

from fastapi.testclient import TestClient
from service import app

public = Path(__file__).resolve().parents[2] / "public"
origin = "http://127.0.0.1:5173"


def process(client, method, data, params):
    response = client.post(
        "/api/process",
        headers={"Origin": origin},
        files={"input_file": ("input.mp4", data, "video/mp4")},
        data={"method_id": method, "parameters": json.dumps(params)},
    )
    assert response.headers["access-control-allow-origin"] == origin
    return response


def artifacts(client, response):
    assert response.status_code == 200, response.text
    result = {}
    for item in response.json()["artifacts"]:
        download = client.get(item["url"], headers={"Origin": origin})
        assert download.status_code == 200
        assert download.headers["access-control-allow-origin"] == origin
        result[item["filename"]] = download.content
    return result


if __name__ == "__main__":
    with TestClient(app) as client:
        assert client.get("/health").json()["ready"]
        assert (
            process(client, "t005_embed", b"bad", {"codec": "bad"}).status_code == 422
        )
        assert process(client, "t005_recover", b"bad", {}).status_code == 422
        for method in ("t005_embed", "t005_recover"):
            config = json.loads((public / "methods" / (method + ".json")).read_bytes())
            sample = config["examples"][0]
            data = (public / sample["input"]["src"]).read_bytes()
            output = artifacts(
                client, process(client, method, data, sample["parameters"])
            )
            if method == "t005_embed":
                assert set(output) == {"protected.mp4"}
                clean = artifacts(
                    client, process(client, "t005_recover", output["protected.mp4"], {})
                )
                assert not json.loads(clean["intervals.json"])["intervals_seconds"]
            else:
                assert set(output) == {
                    "intervals.json",
                    "recovered.wav",
                    "timeline.png",
                }
                assert output["recovered.wav"][:4] == b"RIFF"
                assert output["timeline.png"][:4] == b"\x89PNG"
                report = json.loads(output["intervals.json"])
                hits = {
                    k
                    for k, score in enumerate(report["scores"])
                    if score >= report["threshold"]
                }
                actual = set(range(150, 300))
                iou = len(hits & actual) / len(hits | actual)
                assert len(report["scores"]) == 500 and iou > 0.65
                print("IoU", iou)
            print(method, sorted(output))
