"""从 GitHub 取一批干净的 LibriSpeech 语音片段，用作校准集和测试集。

为什么不直接下数据集：openslr.org 在本机只有约 10 KB/s，LibriSpeech dev-clean
要跑 9 小时；而 GitHub API 通道可用且有限额，够取几十条。

数据来源：resemble-ai/Resemblyzer 仓库的 audio_data/，里面带着 LibriSpeech 的片段
（test-other 11 个说话人、train-clean-100 多个说话人），正是 Latent-Mark 论文用的数据集之一。

用法：
    python server/prepare_data.py [--per_speaker 3] [--n_test 6]

产出：
    data/calib/   校准集，多说话人
    data/test/    测试集，取自另一个子集，与校准集不重叠

注意：GitHub API 未认证时每小时 60 次请求，本脚本按这个上限控制取数。
"""
from __future__ import annotations

import argparse
import base64
import collections
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = "resemble-ai/Resemblyzer"
REF = "master"
API = "https://api.github.com"
AUDIO_EXT = (".wav", ".flac", ".mp3", ".ogg")


def _get(url: str):
    req = urllib.request.Request(url, headers={"Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r), dict(r.headers)


def fetch_tree():
    data, _ = _get(f"{API}/repos/{REPO}/git/trees/{REF}?recursive=1")
    return [x for x in data.get("tree", []) if x["type"] == "blob"]


def speaker_of(path: str) -> str:
    """LibriSpeech 文件名形如 1688-142285-0000.flac，第一段是说话人 ID。"""
    return Path(path).stem.split("-")[0]


def pick(blobs, subdir: str, per_speaker: int, limit: int | None = None):
    buckets = collections.defaultdict(list)
    for b in blobs:
        if f"audio_data/{subdir}/" in b["path"] and b["path"].lower().endswith(AUDIO_EXT):
            buckets[speaker_of(b["path"])].append(b["path"])
    chosen = []
    for spk in sorted(buckets):
        chosen.extend(sorted(buckets[spk])[:per_speaker])
    return chosen[:limit] if limit else chosen


def download_one(path: str, dest: Path) -> tuple[str, bool, str]:
    try:
        data, _ = _get(f"{API}/repos/{REPO}/contents/{path}?ref={REF}")
        content = data.get("content")
        if not content:
            return path, False, "文件过大，contents 接口不返回内容"
        dest.write_bytes(base64.b64decode(content))
        return path, True, ""
    except Exception as exc:
        return path, False, f"{type(exc).__name__}: {exc}"


def fetch_group(paths, out_dir: Path, workers: int = 8) -> tuple[int, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = [(p, out_dir / f"{speaker_of(p)}_{Path(p).name}") for p in paths]
    ok = fail = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for path, good, msg in pool.map(lambda t: download_one(*t), tasks):
            if good:
                ok += 1
            else:
                fail += 1
                print(f"  失败 {path}: {msg}", file=sys.stderr)
    return ok, fail


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_root", default=str(root / "data"))
    ap.add_argument("--per_speaker", type=int, default=3, help="校准集每个说话人取几条")
    ap.add_argument("--n_test", type=int, default=6)
    args = ap.parse_args()

    blobs = fetch_tree()
    calib_paths = pick(blobs, "librispeech_test-other", args.per_speaker)
    test_paths = pick(blobs, "librispeech_train-clean-100", 1, limit=args.n_test)

    total = len(calib_paths) + len(test_paths)
    print(f"准备取 {len(calib_paths)} 条校准语音 + {len(test_paths)} 条测试语音 = {total} 次 API 请求")
    if total > 55:
        print("请求数接近未认证限额（60/小时），建议调小 --per_speaker 或 --n_test", file=sys.stderr)
        return 2

    out_root = Path(args.out_root)
    ok1, f1 = fetch_group(calib_paths, out_root / "calib")
    ok2, f2 = fetch_group(test_paths, out_root / "test")

    print(f"校准集：{ok1} 条成功 / {f1} 失败 -> {out_root / 'calib'}")
    print(f"测试集：{ok2} 条成功 / {f2} 失败 -> {out_root / 'test'}")

    try:
        data, _ = _get(f"{API}/rate_limit")
        print("API 剩余额度：", data["resources"]["core"]["remaining"])
    except Exception:
        pass

    if ok1 < 10:
        print("校准集太小，建议重试或换数据源", file=sys.stderr)
        return 1
    print("校准与测试来源不重叠。验收用的野生音频（自己录的中文）之后放到 data/wild/。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
