#!/usr/bin/env python3
"""Direct HTTP verification of the A095 FastAPI service.

This exercises the same synchronous multipart contract used by the course
platform: POST /process, wait for the real CPU inference, then download the
audio and metrics artifacts.
"""
import argparse
import json
import time
from pathlib import Path
from urllib.parse import urljoin

import requests


def default_audio() -> Path:
    script = Path(__file__).resolve()
    candidates = [
        script.parents[2] / "platform" / "frontend" / "public" / "samples" / "a095_voice_anonymization" / "input.wav",
        script.parents[4] / "public" / "samples" / "a095_voice_anonymization" / "input.wav",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--endpoint", default="http://127.0.0.1:8000/process")
    parser.add_argument("--audio", default=str(default_audio()))
    parser.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "data" / "verification"))
    parser.add_argument("--method-id", default="a095_voice_anonymization")
    parser.add_argument("--preset", default="smooth21")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--timeout", type=float, default=1500)
    parser.add_argument("--health-only", action="store_true")
    args = parser.parse_args()

    base = args.endpoint.rsplit("/", 1)[0] + "/"
    health = requests.get(urljoin(base, "healthz"), timeout=30)
    print(f"health HTTP {health.status_code}: {health.text}")
    health.raise_for_status()
    if args.health_only:
        return 0

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    parameters = {"projection_preset": args.preset, "diffusion_steps": args.steps}
    audio_path = Path(args.audio)
    print(f"POST {args.endpoint} audio={audio_path} parameters={parameters}")
    started = time.time()
    with audio_path.open("rb") as handle:
        response = requests.post(
            args.endpoint,
            data={"method_id": args.method_id, "parameters": json.dumps(parameters)},
            files={"audio": (audio_path.name, handle, "audio/wav")},
            timeout=(30, args.timeout),
        )
    elapsed = time.time() - started
    print(f"HTTP {response.status_code} in {elapsed:.2f}s")
    if response.status_code != 200:
        print(response.text)
        return 1
    payload = response.json()
    print(f"message: {payload.get('message')}")
    artifacts = payload.get("artifacts", [])
    if not artifacts:
        print("no artifacts returned")
        return 1

    downloaded = []
    for index, artifact in enumerate(artifacts):
        url = urljoin(args.endpoint, artifact["url"])
        print(f"artifact[{index}] {artifact.get('kind')} {artifact.get('label')} -> {url}")
        result = requests.get(url, timeout=120)
        result.raise_for_status()
        filename = artifact.get("filename") or f"artifact_{index}"
        target = out_dir / filename
        target.write_bytes(result.content)
        downloaded.append({"artifact": artifact, "file": str(target), "bytes": len(result.content)})
        print(f"  saved {target} ({len(result.content)} bytes)")

    audio_files = [item for item in downloaded if item["artifact"].get("kind") == "audio"]
    if audio_files:
        data = Path(audio_files[0]["file"]).read_bytes()[:12]
        if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
            print("downloaded audio is not a WAV file")
            return 1
    metrics_files = [item for item in downloaded if item["artifact"].get("kind") == "json"]
    metrics = None
    if metrics_files:
        metrics = json.loads(Path(metrics_files[0]["file"]).read_text(encoding="utf-8"))
        print(json.dumps(metrics.get("speaker_similarity", {}), ensure_ascii=False, indent=2))
        print(json.dumps(metrics.get("timing", {}), ensure_ascii=False, indent=2))

    summary = {
        "endpoint": args.endpoint,
        "parameters": parameters,
        "http_status": response.status_code,
        "elapsed_seconds": round(elapsed, 2),
        "message": payload.get("message"),
        "artifacts": downloaded,
        "metrics": metrics,
    }
    (out_dir / "verification.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"verification saved to {out_dir / 'verification.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())