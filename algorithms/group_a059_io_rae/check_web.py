"""Run the course fixture through the HTTP service, locally or over a tunnel."""

import argparse
from email import policy
from email.parser import BytesParser
from hashlib import sha256
import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import uuid4

from audio_privacy import decode_wav, interval_frames


BASE = Path(__file__).resolve().parent
PASSWORD = "http-smoke-fixture-2026"


def post(url, fields, files, *, timeout=30):
    boundary = uuid4().hex
    pieces = []
    for name, value in fields.items():
        pieces.extend((f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n'.encode(),
                       value.encode("utf-8"), b"\r\n"))
    for name, (filename, content) in files.items():
        pieces.extend((f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"; filename="{filename}"\r\n'
                       "Content-Type: application/octet-stream\r\n\r\n".encode(), content, b"\r\n"))
    pieces.append(f"--{boundary}--\r\n".encode())
    request = Request(url, data=b"".join(pieces),
                      headers={"Content-Type": f"multipart/form-data; boundary={boundary}"}, method="POST")
    return urlopen(request, timeout=timeout)


def rejected(url, fields, files, code):
    try:
        with post(url, fields, files):
            pass
    except HTTPError as error:
        with error:
            if error.code == code:
                return
            raise AssertionError(f"Expected HTTP {code}, got {error.code}") from error
    raise AssertionError(f"Expected HTTP {code} from {url}")


def generate(base_url, wav, timing, additional_fields=None):
    fields = {**timing, "password": PASSWORD, **(additional_fields or {})}
    with post(base_url + "/api/protect", fields,
              {"original": ("sample.wav", wav)}) as response:
        assert response.headers["Cache-Control"] == "no-store"
        content_type = response.headers["Content-Type"]
        message = BytesParser(policy=policy.default).parsebytes(
            f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode() + response.read()
        )
    return {part.get_param("name", header="content-disposition"): (part.get_filename(), part.get_payload(decode=True))
            for part in message.iter_parts()}


def run(base_url, single=False):
    with urlopen(base_url + "/api/health", timeout=10) as response:
        assert json.load(response)["status"] == "ok"
    wav = (BASE / "demo" / "sample.wav").read_bytes()
    timing = json.loads((BASE / "demo" / "sample.json").read_text(encoding="utf-8"))
    files = generate(base_url, wav, timing)
    assert set(files) == {"protected", "package"}
    before, after = decode_wav(wav), decode_wav(files["protected"][1])
    first, last = interval_frames(before, timing["start"], timing["end"])
    first, last = first * before.frame_size, last * before.frame_size
    assert any(before.pcm[first:last]) and after.pcm[first:last] == bytes(last - first)
    assert before.pcm[:first] == after.pcm[:first] and before.pcm[last:] == after.pcm[last:]
    rejected(base_url + "/api/recover", {"password": "incorrect-demo-password"}, files, 400)
    name, content = files["protected"]
    changed = content[:-1] + bytes([content[-1] ^ 1])
    rejected(base_url + "/api/recover", {"password": PASSWORD}, {**files, "protected": (name, changed)}, 400)
    with post(base_url + "/api/recover", {"password": PASSWORD}, files) as response:
        assert response.headers["X-Audio-SHA256"] == sha256(wav).hexdigest()
        assert response.read() == wav
    print("HTTP OK: health, mute interval, untouched context samples, wrong password, tampering, byte-exact recovery")
    if single:
        files = generate(base_url, wav, timing, {"include_carrier": "1"})
        assert set(files) == {"protected", "package", "carrier"}
        single_input = {"carrier": files["carrier"]}
        assert decode_wav(files["carrier"][1]) == after
        rejected(base_url + "/api/recover", {"password": "incorrect-demo-password"}, single_input, 400)
        rejected(base_url + "/api/recover", {"password": PASSWORD}, files, 400)
        with post(base_url + "/api/recover", {"password": PASSWORD}, single_input) as response:
            assert response.read() == wav
        print("HTTP OK: playable single-file carrier, rejected mixed modes and wrong password, byte-exact recovery")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8765")
    parser.add_argument("--carrier", action="store_true", help="Verify the optional compact carrier workflow too")
    args = parser.parse_args()
    run(args.base_url.rstrip("/"), args.carrier)
