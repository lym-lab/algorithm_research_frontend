"""End-to-end smoke checks through a running deployment or SSH tunnel."""

import argparse
import json
from pathlib import Path
import sys
from time import monotonic, sleep
from urllib.error import HTTPError
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from check_web import post, run


def locate(base, phrase, files, timeout):
    deadline = monotonic() + 25
    while True:
        try:
            with post(base + "/api/locate", {"phrase": phrase}, files, timeout=timeout) as response:
                return json.load(response)
        except HTTPError as error:
            with error:
                if error.code != 429 or monotonic() >= deadline:
                    raise
        sleep(2)


def main(base, expect, check_locator=False, locator_timeout=90):
    with urlopen(base + "/api/health", timeout=10) as response:
        info = json.load(response)
    if info.get("status") != "ok" or info.get("locator_enabled") != (expect == "asr"):
        raise RuntimeError(f"Wrong deployment mode: {info!r}, expected {expect}")
    with urlopen(base + "/", timeout=10) as response:
        assert 'id="include-carrier"' in response.read().decode("utf-8")
    run(base, single=True)
    if expect == "asr":
        print("CPU locator model loaded; use --check-locator to probe inference latency separately.")
    if check_locator:
        fixture = ROOT / "evaluation" / "natural" / "2277-149896-0000.wav"
        files = {"original": (fixture.name, fixture.read_bytes())}
        span = locate(base, "mind owing", files, locator_timeout)
        assert span["status"] == "located" and 0 < float(span["start"]) < float(span["end"]) < 8
        assert locate(base, "not a present keyword", files, locator_timeout) == {"status": "missing"}
        print(f"CPU English locator OK: {span['start']}–{span['end']} s; absent phrase reported")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8765")
    parser.add_argument("--expect", choices=("base", "asr"), default="base")
    parser.add_argument("--check-locator", action="store_true", help="Run two CPU inference requests")
    parser.add_argument("--locator-timeout", type=float, default=90)
    args = parser.parse_args()
    if args.check_locator and (args.expect != "asr" or args.locator_timeout <= 0):
        parser.error("--check-locator requires --expect asr and a positive --locator-timeout")
    main(args.base_url.rstrip("/"), args.expect, args.check_locator, args.locator_timeout)
