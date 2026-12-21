"""End-to-end localhost smoke test for the course multipart adapter."""

import json
from http.server import HTTPServer
from pathlib import Path
from threading import Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from platform_api import Handler

root = Path(__file__).resolve().parents[2]
base_audio = (root / "public/samples/a039_keybound/input.wav").read_bytes()
sample_marked = (root / "public/samples/a039_keybound/marked.wav").read_bytes()
server = HTTPServer(("127.0.0.1", 0), Handler)
Thread(target=server.serve_forever, daemon=True).start()
base = f"http://127.0.0.1:{server.server_port}"
boundary = "keybound-course-smoke"


def post(audio, mode="embed", message="1011001010010110", secret="0011100101011010"):
    fields = {
        "method_id": b"a039_keybound",
        "parameters": json.dumps({"mode": mode, "message": message, "secret": secret}).encode(),
        "input_file": audio,
    }
    body = bytearray()
    for name, value in fields.items():
        body.extend(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n".encode())
        body.extend(value)
        body.extend(b"\r\n")
    body.extend(f"--{boundary}--\r\n".encode())
    request = Request(base + "/process", body, {
        "Content-Type": f"multipart/form-data; boundary={boundary}",
        "Origin": "http://127.0.0.1:5173",
    })
    try:
        with urlopen(request, timeout=120) as response:
            assert response.headers.get("Access-Control-Allow-Origin") == "http://127.0.0.1:5173"
            return response.status, json.load(response)
    except HTTPError as error:
        return error.code, json.load(error)


def result_data(result, kind):
    url = next(item["url"] for item in result["artifacts"] if item["kind"] == kind)
    with urlopen(base + url, timeout=30) as response:
        return response.read()


try:
    status, embedded = post(base_audio)
    assert status == 200, (status, embedded)
    marked = result_data(embedded, "audio")
    first = json.loads(result_data(embedded, "json"))
    assert first["source_verified"] and first["voted_match_bits"] == 16

    status, verified = post(marked, mode="verify")
    second = json.loads(result_data(verified, "json"))
    assert status == 200 and second["source_verified"] and second["voted_match_bits"] == 16

    status, packaged = post(sample_marked, mode="verify")
    assert status == 200 and json.loads(result_data(packaged, "json"))["source_verified"]

    status, wrong = post(marked, mode="verify", secret="1101001101010001")
    wrong_result = json.loads(result_data(wrong, "json"))
    assert status == 200 and not wrong_result["source_verified"] and wrong_result["voted_match_bits"] == 8

    status, clean = post(base_audio, mode="verify")
    assert status == 200 and not json.loads(result_data(clean, "json"))["source_verified"]

    status, invalid = post(base_audio, message="bad")
    assert status == 400, (status, invalid)
    print("PASS: embed, download, verify, packaged sample, wrong key, clean audio, CORS, invalid input")
finally:
    server.shutdown()
    server.server_close()
