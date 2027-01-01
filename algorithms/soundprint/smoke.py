"""Run after starting serve.py. Pass --all to check the 12 frozen model profiles too."""
import hashlib
import json
import urllib.request as http
import urllib.error
from pathlib import Path
from urllib.parse import urljoin

public = Path(__file__).resolve().parents[2] / "public"
method = json.loads((public / "methods/soundprint.json").read_bytes())
url = method["adapter"]["endpoint"]
sample = public / "samples/soundprint"
audio = (sample / "input.wav").read_bytes()
params = method["examples"][0]["parameters"]
boundary = "soundprint-test-A4F87"

def submit(data, settings):
    body = b""
    for name, payload in [("method_id", b"soundprint"), ("parameters", json.dumps(settings).encode()), ("audio", data)]:
        suffix = '; filename="demo.wav"' if name == "audio" else ""
        body += (f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"{suffix}\r\n\r\n').encode()+payload+b"\r\n"
    body += f"--{boundary}--\r\n".encode()
    req = http.Request(url, body, {"Origin":"http://127.0.0.1:5173","Content-Type":"multipart/form-data; boundary="+boundary})
    with http.urlopen(req, timeout=600) as res:
        assert res.headers["Access-Control-Allow-Origin"] == "http://127.0.0.1:5173"
        return json.load(res)

for raw, options in [(audio, dict(params, message="1")), (audio, dict(params, blend="2")), (b"invalid",params)]:
    try:
        submit(raw,options)
    except urllib.error.HTTPError as e:
        assert e.code == 400 and json.load(e)["error"]
    else:
        raise RuntimeError("Invalid request accepted")
response = submit(audio,params)
assert len(response["artifacts"]) == 4
for item in response["artifacts"]:
    with http.urlopen(urljoin(url,item["url"]),timeout=10) as f:
        payload = f.read()
        assert payload
        if item["kind"] == "json":
            r=json.loads(payload)
            assert r["parameters"] == params and r["input_sha256"] == hashlib.sha256(audio).hexdigest()
            expected = json.loads((sample/"report.json").read_bytes())
            for key in ("weight_sha256", "decoded", "correct_bits"):
                assert r[key] == expected[key], key
            print(r["decoded"],r["correct_bits"])
print("PASS",response["message"])

if __name__ == "__main__":
    import argparse
    import os
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true", help="check all frozen profiles")
    if parser.parse_args().all:
        home = Path(os.environ.get("SOUNDPRINT_HOME", Path(__file__).parent / "runtime"))
        root = home / "outputs/local-demo"
        rows = json.loads((public.parent / "docs/soundprint/CPU-check.json").read_bytes())
        profiles = set()
        for row in rows:
            n = row["length"]
            profile = f"{row['codec']}_{n}_{row['epoch']}"
            wav = root / ("codex-ljspeech-full/LJSpeech-1.1/wavs/LJ001-0010.wav" if n == 30 else "web/LJ001-0039.wav")
            settings = dict(params, profile=profile, message=row["target"], blend="0.25")
            result = submit(wav.read_bytes(), settings)
            artifact = next(x for x in result["artifacts"] if x["kind"] == "json")
            with http.urlopen(urljoin(url, artifact["url"]), timeout=15) as f:
                report = json.load(f)
            assert report["parameters"] == settings, profile
            assert report["weight_sha256"] == row["sha256"], profile
            assert report["decoded"] == row["cpu"], profile
            profiles.add(profile)
            print("PASS", profile, report["correct_bits"], flush=True)
        assert len(profiles) == len(rows) == 12
