"""Run real HTTP requests and crop regressions. Saves a JSON summary."""

import json
from pathlib import Path
import threading
import time
from urllib.request import Request, urlopen
from urllib.error import HTTPError

import numpy as np

import server
from prepare_demo import prepare
from crop_extract import recover
from watermark import chaotic_mask, embed, read_bits, read_wav
from crop_extract import m_sequence


ROOT = Path(__file__).resolve().parent
prepare()
original = read_wav(ROOT / "data/original/original.wav")
marked = read_wav(ROOT / "data/watermarked/marked.wav")
expected = read_bits(ROOT / "watermark/watermark.txt")
key = read_bits(ROOT / "crop_key.txt")
records = []
# These are the six checked-in fixtures used by the final report.
sample_directory = ROOT / "crop_samples"
final_cases = [
    (path.stem, read_wav(path))
    for path in sorted(sample_directory.glob("T0[1-6]_*.wav"))
]
assert len(final_cases) == 6, "缺少最终报告使用的六组裁剪样例"
for name, attacked in [
    *final_cases,
    ("remove_start_5s", read_wav(ROOT / "data/cropped/marked_remove_start.wav")),
    ("middle_10_20s", read_wav(ROOT / "data/cropped/marked_middle.wav")),
    ("retain_last_3s", marked[27 * 44100:]),
    ("two_clips", np.r_[marked[3 * 44100:6 * 44100], marked[21 * 44100:24 * 44100]]),
]:
    started = time.perf_counter()
    bits, matches, known = recover(original, attacked, key)
    errors = int(np.count_nonzero(bits != expected))
    assert errors == 0, name
    result = {"case": name, "seconds": round(time.perf_counter() - started, 3),
              "matched_segments": len(matches), "extracted_bits": known, "errors": errors}
    records.append(result)
    print(result, flush=True)
for name, attacked in [("silence", np.zeros(11000)), ("too_short", marked[:1000])]:
    try:
        recover(original, attacked, key)
    except ValueError as error:
        records.append({"case": name, "rejected": True, "reason": str(error)})
    else:
        raise AssertionError(name + " unexpectedly accepted")

# Independent synthetic signal and a new watermark catch accidental reuse of
# the original demo logo or its key.
rng = np.random.default_rng(20261204)
new_original = np.rint(rng.normal(0, 0.08, 30 * 44100) * 32768) / 32768
new_bits = rng.integers(0, 2, 4096, dtype=np.uint8)
new_marked = embed(new_original, new_bits)
new_marked = np.clip(np.rint(new_marked * 32768), -32768, 32767) / 32768
new_key = new_bits ^ chaotic_mask() ^ m_sequence(np.ones(13, dtype=np.uint8))
new_recovered, matches, known = recover(new_original, new_marked[12 * 44100:15 * 44100], new_key)
assert np.array_equal(new_recovered, new_bits)
records.append({"case": "independent_signal_random_watermark_retain_3s", "errors": 0,
                "matched_segments": len(matches), "extracted_bits": known})

http = server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
server.PUBLIC_BASE = f"http://127.0.0.1:{http.server_port}"
threading.Thread(target=http.serve_forever, daemon=True).start()


def request(fields, files):
    boundary = "A076VerificationBoundary"
    body = bytearray()
    for name, text in fields.items():
        body.extend(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{text}\r\n'.encode())
    for name, path in files.items():
        body.extend(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"; filename="{path.name}"\r\nContent-Type: application/octet-stream\r\n\r\n'.encode())
        body.extend(path.read_bytes())
        body.extend(b"\r\n")
    body.extend(f"--{boundary}--\r\n".encode())
    req = Request(server.PUBLIC_BASE + "/process", data=body,
                  headers={"Content-Type": "multipart/form-data; boundary=" + boundary})
    with urlopen(req, timeout=300) as response:
        assert response.headers["Access-Control-Allow-Origin"] == "*"
        return json.load(response)


try:
    assert json.load(urlopen(server.PUBLIC_BASE + "/health"))["status"] == "ok"
    output = request({"method_id": server.METHOD_ID, "parameters": json.dumps({
        "operation": "embed", "watermark_bits": (ROOT / "watermark/watermark.txt").read_text()
    })}, {"original": ROOT / "data/original/original.wav"})
    assert len(output["artifacts"]) == 3
    for artifact in output["artifacts"]:
        assert urlopen(artifact["url"]).read()
    output = request({"method_id": server.METHOD_ID, "parameters": json.dumps({
        "operation": "extract", "key_bits": (ROOT / "crop_key.txt").read_text(),
        "watermark_bits": (ROOT / "watermark/watermark.txt").read_text()
    })}, {"original": ROOT / "data/original/original.wav",
          "attacked": ROOT / "data/cropped/marked_middle.wav"})
    report = json.load(urlopen(output["artifacts"][-1]["url"]))
    assert report["errors"] == 0
    records.append({"case": "http_embed_extract_download", "passed": True})
    try:
        request({"method_id": "wrong", "parameters": "{}"}, {})
    except HTTPError as error:
        assert error.code == 400
        assert "error" in json.load(error)
        records.append({"case": "http_invalid_method", "passed": True})
    else:
        raise AssertionError("invalid method accepted")
finally:
    http.shutdown()
(ROOT / "verification.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
print("All checks passed", flush=True)
