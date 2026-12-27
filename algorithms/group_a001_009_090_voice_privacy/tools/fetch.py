"""带代理/直连回退的文件下载小工具。

用法:
  python tools/fetch.py <url> <dest>
  python tools/fetch.py --check <url>     # 只探测可达性
"""
import sys
import os
import urllib.request
import urllib.error

PROXIES = [None, "http://127.0.0.1:7890"]


def _open(url: str, timeout: int = 30):
    last = None
    for proxy in PROXIES:
        try:
            if proxy:
                op = urllib.request.build_opener(
                    urllib.request.ProxyHandler({"http": proxy, "https": proxy})
                )
            else:
                op = urllib.request.build_opener()
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            return op.open(req, timeout=timeout)
        except Exception as e:  # noqa: BLE001
            last = e
    raise last


def check(url: str) -> None:
    try:
        r = _open(url, timeout=25)
        print(f"OK {r.status} {url} type={r.headers.get('content-type')} len={r.headers.get('content-length')}")
    except Exception as e:  # noqa: BLE001
        print(f"FAIL {url} {type(e).__name__}: {e}")


def fetch(url: str, dest: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
    r = _open(url, timeout=60)
    total = int(r.headers.get("content-length") or 0)
    done = 0
    with open(dest, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r{done / 1e6:.1f}/{total / 1e6:.1f} MB", end="")
    print(f"\n-> {dest} ({done / 1e6:.1f} MB)")


if __name__ == "__main__":
    if sys.argv[1] == "--check":
        check(sys.argv[2])
    else:
        fetch(sys.argv[1], sys.argv[2])
