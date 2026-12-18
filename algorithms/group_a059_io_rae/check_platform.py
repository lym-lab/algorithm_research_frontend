"""Check the platform's actual multipart request and downloadable results."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic
from urllib.error import HTTPError
from urllib.request import urlopen

import check_web
from platform_adapter import METHOD_ID

BASE = Path(__file__).resolve().parent
ORIGIN = "http://127.0.0.1:5173"


def validate(base):
    fixture = (BASE / "evaluation/heldout/8463-294828-0023.wav").read_bytes()
    original_open = check_web.urlopen
    request_start = monotonic()

    def browser_post(request, timeout=30):
        request.add_header("Origin", ORIGIN)
        return urlopen(request, timeout=timeout)

    def invoke(mode, audio, filename, start=3.13, end=4.53):
        fields = {"method_id": METHOD_ID, "parameters": json.dumps(dict(mode=mode, start=start, end=end))}
        with check_web.post(base + "/api/a059/process", fields, {"audio": (filename, audio)}) as response:
            assert response.headers["Access-Control-Allow-Origin"] == ORIGIN
            return {entry["filename"]: entry["url"] for entry in json.load(response)["artifacts"]}

    def artifact(path, media):
        from urllib.request import Request
        with urlopen(Request(base + path, headers={"Origin": ORIGIN}), timeout=30) as response:
            assert response.headers.get_content_type() == media
            assert response.headers["Access-Control-Allow-Origin"] == ORIGIN
            assert response.headers["Cache-Control"] == "no-store"
            return response.read()

    check_web.urlopen = browser_post
    try:
        protected = invoke("protect", fixture, "original.wav")
        assert set(protected) == {"protected.wav", "recoverable.flac"}
        assert artifact(protected["protected.wav"], "audio/wav") != fixture
        carrier = artifact(protected["recoverable.flac"], "audio/flac")
        restored = invoke("recover", carrier, "recoverable.flac")
        assert artifact(restored["restored.wav"], "audio/wav") == fixture
        report = json.loads(artifact(restored["recovery.json"], "application/json"))
        assert report["sha256"] == sha256(fixture).hexdigest()
        for mode, data, start, end in (("protect", fixture, 5, 4), ("recover", carrier[:32], 3.13, 4.53)):
            try:
                invoke(mode, data, "sample", start, end)
            except HTTPError as error:
                with error:
                    assert error.code == 400 and json.load(error)["error"]
            else:
                raise AssertionError("Invalid input did not return HTTP 400")
    finally:
        check_web.urlopen = original_open
    print(f"A059 platform OK: multipart, CORS, WAV/FLAC downloads, exact recovery, input errors ({monotonic()-request_start:.2f} s).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8765")
    validate(parser.parse_args().base_url.rstrip("/"))
