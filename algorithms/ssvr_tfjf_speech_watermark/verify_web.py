# -*- coding: utf-8 -*-
"""Web smoke test: start the server, exercise every chain, assert, shut down.

    python verify_web.py              # default port 8011
    python verify_web.py --port 8012

Chains covered
--------------
1. ``GET  /api/demo``            one-click demo (embed + blind extraction + attacks)
2. ``POST /api/embed``           upload -> embed -> metrics + decoded payload
3. ``POST /api/embed/download``  the watermarked WAV is downloadable
4. ``POST /api/detect``          blind extraction from the downloaded WAV
5. ``POST /api/simulate``        the full 14 + 10 attack batch

The last line prints ``[PASSED]`` and the exit code is 0 when every chain
works; the server is always shut down again.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

PAYLOAD = "LEGIT-2026"
FAILED: list = []


def _free_port(preferred: int) -> int:
    for port in [preferred] + [preferred + k for k in range(1, 20)]:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.3)
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    raise SystemExit("no free port found")


def _get(url: str, timeout: float = 300.0):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.status, r.read()


def _post_multipart(url: str, fields: dict, files: dict, timeout: float = 600.0):
    """``fields``: {name: str}; ``files``: {name: (filename, bytes, content_type)}."""
    boundary = "----ssvrboundary%d" % int(time.time() * 1000)
    body = io.BytesIO()
    for key, value in fields.items():
        body.write(("--%s\r\n" % boundary).encode())
        body.write(('Content-Disposition: form-data; name="%s"\r\n\r\n' % key).encode())
        body.write(("%s\r\n" % value).encode())
    for key, (filename, data, ctype) in files.items():
        body.write(("--%s\r\n" % boundary).encode())
        body.write(('Content-Disposition: form-data; name="%s"; filename="%s"\r\n'
                    % (key, filename)).encode())
        body.write(("Content-Type: %s\r\n\r\n" % ctype).encode())
        body.write(data)
        body.write(b"\r\n")
    body.write(("--%s--\r\n" % boundary).encode())

    req = urllib.request.Request(url, data=body.getvalue(), method="POST")
    req.add_header("Content-Type", "multipart/form-data; boundary=%s" % boundary)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, r.read()


def _check(name: str, ok: bool, detail: str = "") -> None:
    print(f"      [{'OK' if ok else 'FAIL'}]   {name}{(' — ' + detail) if detail else ''}")
    if not ok:
        FAILED.append(name)


def _sample_wav() -> bytes:
    import soundfile as sf

    from wm.sample import load_demo_carrier

    x, _ = load_demo_carrier(ROOT)
    buf = io.BytesIO()
    sf.write(buf, x.astype("float32"), 16000, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8011)
    args = ap.parse_args()

    port = _free_port(args.port)
    base = f"http://{args.host}:{port}"
    print(f"[verify] starting server on {base}")

    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.server:app",
         "--app-dir", str(ROOT), "--host", args.host, "--port", str(port)],
        cwd=str(ROOT), env=env,
        stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT,
    )
    try:
        healthy = False
        for _ in range(80):
            try:
                status, _ = _get(base + "/api/health", timeout=3)
                healthy = status == 200
                if healthy:
                    break
            except Exception:  # noqa: BLE001
                time.sleep(0.5)
        if not healthy:
            print("[verify] server did not become healthy")
            return 1
        print("[verify] server is up")

        sample = _sample_wav()

        # 1) one-click demo ------------------------------------------------
        print("[1/5] GET /api/demo")
        _, raw = _get(base + "/api/demo")
        demo = json.loads(raw)
        _check("回检 BER = 0", demo["metrics"]["ber_percent"] == 0.0,
               f"BER={demo['metrics']['ber_percent']}")
        _check("载荷可还原", demo["decoded_text"] == demo["payload_text"],
               f"{demo['decoded_text']!r}")
        _check("攻击表非空", len(demo["rows"]) >= 11, f"{len(demo['rows'])} 行")
        print(f"      载波：{demo['source']}；SNR={demo['metrics']['snr_db']} dB")

        # 2) upload + embed ------------------------------------------------
        print("[2/5] POST /api/embed")
        fields = {"j": "8", "d": "0.3", "adaptive": "true", "payload": PAYLOAD,
                  "seed": "20260315", "recon_mode": "paper"}
        _, raw = _post_multipart(base + "/api/embed", fields,
                                 {"file": ("sample.wav", sample, "audio/wav")})
        emb = json.loads(raw)
        _check("SNR > 10 dB", emb["metrics"]["snr_db"] > 10.0,
               f"SNR={emb['metrics']['snr_db']}")
        _check("回检 BER = 0", emb["metrics"]["ber_percent"] == 0.0)
        _check("载荷可还原", emb["decoded_text"] == PAYLOAD, f"{emb['decoded_text']!r}")

        # 3) download ------------------------------------------------------
        print("[3/5] POST /api/embed/download")
        _, wm = _post_multipart(base + "/api/embed/download", fields,
                                {"file": ("sample.wav", sample, "audio/wav")})
        _check("返回 WAV", wm[:4] == b"RIFF" and len(wm) > 1000, f"{len(wm)} bytes")

        # 4) blind extraction ---------------------------------------------
        print("[4/5] POST /api/detect")
        _, raw = _post_multipart(base + "/api/detect",
                                 {"j": "8", "n_bits": "500"},
                                 {"file": ("watermarked.wav", wm, "audio/wav")})
        det = json.loads(raw)
        _check("盲提取还原出载荷", str(det["decoded_text"]).startswith(PAYLOAD),
               f"{str(det['decoded_text'])[:24]!r}")

        # 5) full attack batch --------------------------------------------
        print("[5/5] POST /api/simulate")
        _, raw = _post_multipart(base + "/api/simulate",
                                 {"j": "8", "d": "0.3", "adaptive": "true"},
                                 {"file": ("sample.wav", sample, "audio/wav")})
        sim = json.loads(raw)
        _check("14 + 10 攻击 + 1 真实场景", len(sim["rows"]) == 25, f"{len(sim['rows'])} 行")

    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:  # noqa: BLE001
            proc.kill()

    if FAILED:
        print(f"[verify] {len(FAILED)} check(s) failed: {', '.join(FAILED)}")
        return 1
    print("[PASSED]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
