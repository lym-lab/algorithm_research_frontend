#!/usr/bin/env python3
"""Download and SHA-256 verify every weight file A095 offline inference needs.

Fills the Hugging Face cache with the Whisper-small / HuBERT / BigVGAN files
that the service reads with HF_HUB_OFFLINE=1, and copies the five official
pretrained checkpoints into voice-anon-simple/Projected CFG Anonymization/pretrained/.
Existing verified files are kept and partial downloads resume, so the script is
safe to re-run. A local bf16 HuBERT model.safetensors (see
work/scripts/convert_hubert_bf16.py) is accepted in place of the official fp32
pytorch_model.bin. Only the Python standard library is required.
"""
import argparse
import hashlib
import os
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PRETRAINED = ROOT / "voice-anon-simple" / "Projected CFG Anonymization" / "pretrained"
ATTEMPTS = 3
MIRRORS = ("https://hf-mirror.com", "https://huggingface.co")

# destination relative to pretrained/ -> (repo, commit, path in repo, bytes, sha256)
PRETRAINED = {
    "seedvc_v2/v2/ar_base.pth": (
        "Plachta/Seed-VC",
        "257283f9f41585055e8f858fba4fd044e5caed6e",
        "v2/ar_base.pth",
        358846893,
        "42e2afabf97e5d856580af1f81a9705423b4fb21bb9475cece9925b62355cc5c",
    ),
    "seedvc_v2/v2/cfm_small.pth": (
        "Plachta/Seed-VC",
        "257283f9f41585055e8f858fba4fd044e5caed6e",
        "v2/cfm_small.pth",
        353349694,
        "73ae18615dc8cb01710086629973198226dedc63ebeaab0aee17863d767b3474",
    ),
    "astral/bsq32/bsq32_light.pth": (
        "Plachta/ASTRAL-quantization",
        "4a2e9679f76eb03753adc8c503e3c23bb9c22f26",
        "bsq32/bsq32_light.pth",
        78156693,
        "b01d6ba14a7af57ecc02b3eb5897a7e2abdaefab06b3f218d6709dc98b0e83a3",
    ),
    "astral/bsq2048/bsq2048_light.pth": (
        "Plachta/ASTRAL-quantization",
        "4a2e9679f76eb03753adc8c503e3c23bb9c22f26",
        "bsq2048/bsq2048_light.pth",
        78181599,
        "d7953115a60609c72a50bc79e88aa7248ffd4444b3912f89e8375ec1c6485fc6",
    ),
    "campplus/campplus_cn_common.bin": (
        "funasr/campplus",
        "e4b6ede7ce16997aff4ae69fbca1f0175e2afede",
        "campplus_cn_common.bin",
        28036335,
        "3388cf5fd3493c9ac9c69851d8e7a8badcfb4f3dc631020c4961371646d5ada8",
    ),
}

# repo -> (commit, {filename in repo: (bytes, sha256)})
HF_CACHE = {
    "openai/whisper-small": (
        "973afd24965f72e36ca33b3055d56a652f456b4d",
        {
            "added_tokens.json": (34604, "9715fd2243b6f06a5858b5e32950d2853f73dd5bc201aafcf76f5082a2d8acd1"),
            "config.json": (1967, "e6a2b489da1b5aed65a8eb8d1e7466fa867ad5643a8bc138ba708bd56b2875c4"),
            "generation_config.json": (3868, "71565b8ef50d0bf7a1193ed4bbed195b94e70c18894d81bba2f1233dcec3ab53"),
            "merges.txt": (493869, "2df2990a395e35e8dfbc7511e08c12d56018d8d04691e0133e5d63b21e154dc6"),
            "normalizer.json": (52666, "bf1c507dc8724ca9cf9903640dacfb69dae2f00edee4f21ceba106a7392f26dd"),
            "preprocessor_config.json": (184990, "9b5cd03a36fbb8a627c64d98a5b5b126ead95a77720723944487311f0110b666"),
            "special_tokens_map.json": (2194, "e67ae3a0aaa99abcd9f187138e12db1f65c16a14761c50ef10eef2c174a7a691"),
            "tokenizer_config.json": (282683, "2a4c4281cf9f51ac6ccc406fdc711a087afe6530f671fa7b80953edc498275ce"),
            "tokenizer.json": (2480466, "27fc476bfe7f17299480be2273fc0608e4d5a99aba2ab5dec5374b4482d1a566"),
            "vocab.json": (835550, "8f680bba319e01a653d2e8a5dbc17a9157179e0576e6ce74ce0c06356c6e24f9"),
        },
    ),
    "nvidia/bigvgan_v2_22khz_80band_256x": (
        "633ff708ed5b74903e86ff1298cf4a98e921c513",
        {
            "config.json": (1405, "88a1f47acf747db0b21e97a389d838566147f7a5464583ff5c8d819d870f03ee"),
            "bigvgan_generator.pt": (449228171, "e95ba25972d3de0628d99cd156e9315a9c018899bf739988959ebe3544080ced"),
        },
    ),
    "facebook/hubert-large-ll60k": (
        "ff022d095678a2995f3c49bab18a96a9e553f782",
        {
            "config.json": (1600, "52e48f7f44bf7f1be327cc3e82368681acf0cc8c5538d757eae9e6685bfe2b16"),
            "preprocessor_config.json": (212, "a2254a5b58f72cd4de3632f8eee64f3f098b7c1402128d2f419e7d00ae13e335"),
            "pytorch_model.bin": (1261920069, "45a299050945479a68cffe2ab7a63fd08931718ba18f05a42dbb86a5164178e0"),
        },
    ),
}

# Verified files that may stand in for an official HF file. The bf16
# model.safetensors is produced locally by work/scripts/convert_hubert_bf16.py.
ALTERNATIVES = {
    "facebook/hubert-large-ll60k": {
        "pytorch_model.bin": (
            ("model.safetensors", 630926216, "33d7c5c88da9b4252ff41d08c07f68ce489ba0b9ed4791a3890fcd3ce7cbb542"),
        ),
    },
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verified(path: Path, size: int, sha: str) -> bool:
    return path.is_file() and path.stat().st_size == size and sha256_file(path) == sha


def endpoints() -> list[str]:
    ordered = []
    env = os.environ.get("HF_ENDPOINT", "").strip()
    if env:
        ordered.append(env.rstrip("/"))
    for url in MIRRORS:
        if url not in ordered:
            ordered.append(url)
    return ordered


def resolve_cache(explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit.expanduser().resolve()
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"]).expanduser().resolve()
    hf_home = os.environ.get("HF_HOME")
    base = Path(hf_home).expanduser() if hf_home else Path.home() / ".cache" / "huggingface"
    return (base / "hub").resolve()


def stream(url: str, part: Path, size: int) -> None:
    offset = part.stat().st_size if part.is_file() else 0
    if offset > size:
        part.unlink()
        offset = 0
    if offset == size:
        return
    headers = {"User-Agent": "a095-weights-fetch/1.0"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=60) as response:
        resumable = bool(offset) and getattr(response, "status", None) == 206
        written = offset if resumable else 0
        step = 64 * 1024 * 1024
        next_report = (written // step + 1) * step
        with part.open("ab" if resumable else "wb") as out:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                written += len(chunk)
                if written >= next_report:
                    print(f"       {written // (1024 * 1024)}/{size // (1024 * 1024)} MiB", flush=True)
                    next_report += step
    if part.stat().st_size < size:
        raise OSError(f"连接提前结束：已下载 {part.stat().st_size:,} / {size:,} B")


def download(url: str, dest: Path, size: int, sha: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    last_error: Exception | None = None
    for attempt in range(1, ATTEMPTS + 1):
        try:
            stream(url, part, size)
            actual_size = part.stat().st_size
            actual_sha = sha256_file(part)
            if actual_size != size or actual_sha != sha:
                part.unlink(missing_ok=True)
                raise ValueError(
                    f"校验失败：{dest.name} 实际 {actual_size} B / {actual_sha}，期望 {size} B / {sha}"
                )
            part.replace(dest)
            return
        except Exception as exc:
            last_error = exc
            if attempt < ATTEMPTS:
                print(f"[retry] 第 {attempt} 次失败：{exc}；3 秒后重试", file=sys.stderr, flush=True)
                time.sleep(3)
    assert last_error is not None
    raise last_error


def fetch(label: str, dest: Path, size: int, sha: str, urls: list[str], check: bool) -> bool:
    if verified(dest, size, sha):
        print(f"[skip] {label}")
        return True
    if check:
        state = "大小或 SHA-256 不符" if dest.exists() else "缺失"
        print(f"[miss] {label}（{state}，需要 {size:,} B）")
        return False
    if dest.exists():
        print(f"[warn] {label} 已存在但大小或 SHA-256 不符，重新下载")
    errors = []
    for url in urls:
        print(f"[get ] {label} ({size:,} B) <- {url}", flush=True)
        try:
            download(url, dest, size, sha)
            print(f"[ok  ] {label}")
            return True
        except Exception as exc:
            errors.append(f"{url}: {exc}")
            print(f"[fail] {exc}", file=sys.stderr, flush=True)
    raise SystemExit(f"下载失败：{label}\n" + "\n".join(errors))


def prepare_repo(cache: Path, repo: str, commit: str, files: dict, eps: list[str], check: bool) -> tuple[bool, bool]:
    repo_dir = cache / ("models--" + repo.replace("/", "--"))
    snapshot = repo_dir / "snapshots" / commit
    ok = True
    alt_used = False
    for name, (size, sha) in sorted(files.items(), key=lambda item: item[1][0]):
        alt = next(
            (
                entry
                for entry in ALTERNATIVES.get(repo, {}).get(name, ())
                if verified(snapshot / entry[0], entry[1], entry[2])
            ),
            None,
        )
        if alt is not None:
            print(f"[skip] cache:{repo}/{name}（已由 {alt[0]} 替代，SHA-256 校验通过）")
            alt_used = True
            continue
        urls = [f"{ep}/{repo}/resolve/{commit}/{name}" for ep in eps]
        ok = fetch(f"cache:{repo}/{name}", snapshot / name, size, sha, urls, check) and ok
    refs = repo_dir / "refs" / "main"
    current = refs.read_text().strip() if refs.is_file() else None
    if current != commit:
        if check:
            print(f"[miss] cache:{repo} refs/main -> {commit}")
            ok = False
        elif ok:
            refs.parent.mkdir(parents=True, exist_ok=True)
            refs.write_text(commit)
            print(f"[ok  ] cache:{repo} refs/main -> {commit}")
    return ok, alt_used


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--check", action="store_true", help="只校验现有文件与 refs/main，不下载")
    parser.add_argument("--hf-cache", type=Path, default=None, help="HF 缓存目录（默认 HF_HUB_CACHE 或 HF_HOME/hub 或 ~/.cache/huggingface/hub）")
    parser.add_argument("--pretrained-dir", type=Path, default=None, help="pretrained 目录（默认 voice-anon-simple/Projected CFG Anonymization/pretrained）")
    args = parser.parse_args()

    pretrained = (args.pretrained_dir or DEFAULT_PRETRAINED).expanduser().resolve()
    cache = resolve_cache(args.hf_cache)
    eps = endpoints()
    hf_files = sum(len(files) for _, files in HF_CACHE.values())
    total_files = len(PRETRAINED) + hf_files
    total_bytes = sum(size for _, _, _, size, _ in PRETRAINED.values()) + sum(
        size for _, files in HF_CACHE.values() for size, _ in files.values()
    )
    print(f"HF 缓存目录：{cache}")
    print(f"pretrained 目录：{pretrained}")
    print(f"下载源顺序：{' -> '.join(eps)}")
    if args.check:
        print("模式：只校验（--check）")

    all_ok = True
    alt_used = False
    for repo, (commit, files) in sorted(
        HF_CACHE.items(), key=lambda item: sum(size for size, _ in item[1][1].values())
    ):
        repo_ok, repo_alt = prepare_repo(cache, repo, commit, files, eps, args.check)
        all_ok = repo_ok and all_ok
        alt_used = alt_used or repo_alt
    for rel, (repo, commit, src, size, sha) in sorted(PRETRAINED.items(), key=lambda item: item[1][3]):
        urls = [f"{ep}/{repo}/resolve/{commit}/{src}" for ep in eps]
        all_ok = fetch(f"pretrained/{rel}", pretrained / rel, size, sha, urls, args.check) and all_ok

    if not all_ok:
        raise SystemExit("校验未通过：缺少或损坏的文件见上方 [miss]。去掉 --check 后重新运行可下载补齐。")
    if not args.check:
        cache.mkdir(parents=True, exist_ok=True)
        version = cache / "version.txt"
        if not version.exists():
            version.write_text("1")
    if alt_used:
        actual = total_bytes - 1261920069 + 630926216
        print(
            f"\n全部 {total_files} 项权重/缓存已就绪并通过 SHA-256 校验"
            f"（HuBERT 使用等效 bf16 model.safetensors，实际 {actual:,} B，约 {actual / 1024**3:.2f} GiB）。"
        )
    else:
        print(
            f"\n全部 {total_files} 个文件（{total_bytes:,} B，约 {total_bytes / 1024**3:.2f} GiB）"
            "已就绪并通过 SHA-256 校验。"
        )


if __name__ == "__main__":
    main()
