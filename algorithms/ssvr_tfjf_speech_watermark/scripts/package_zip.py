"""Package the project into a real ZIP archive (deliverable for the course).

    python scripts/package_zip.py --out ../ssvr_tfjf_watermark.zip

Excluded by default: caches, run logs, machine-specific manifests and the
scratch files used while developing.  Everything needed to run the demo
(including ``data/thchs30/wav``) is kept.
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

EXCLUDE_DIRS = {"__pycache__", ".venv", "venv", "node_modules", ".pytest_cache",
                ".git", ".idea", ".vscode"}
EXCLUDE_SUFFIXES = {".pyc", ".pyo", ".log"}
EXCLUDE_NAMES = {"_cmp.py", "_embed.json", "_t_attack.py", "_merge_pesq.py",
                 "manifest_abs.txt", ".DS_Store", "Thumbs.db"}
# The desktop previewer may hold an older manual open; keep exactly one manual
# in the archive and always ship the newest content under the canonical name.
MANUAL_CANON = "线下演示与部署操作手册.docx"
MANUAL_VARIANTS = ("线下演示与部署操作手册.docx", "线下演示与部署操作手册_更新版.docx")
EXCLUDE_NAMES.update(MANUAL_VARIANTS)
EXCLUDE_KEYS = ("id_rsa", "ssvr_rsa", "ssvr_ed25519", ".pem", ".key", ".env")


def newest_manual(root: Path):
    """Return the most recently written manual .docx, or None."""
    cands = [root / "docs" / v for v in MANUAL_VARIANTS]
    cands = [c for c in cands if c.exists() and c.stat().st_size > 0]
    if not cands:
        return None
    return max(cands, key=lambda p: p.stat().st_mtime)


def should_skip(rel: Path) -> bool:
    if any(part in EXCLUDE_DIRS for part in rel.parts):
        return True
    if rel.suffix.lower() in EXCLUDE_SUFFIXES:
        return True
    if rel.name in EXCLUDE_NAMES:
        return True
    low = rel.as_posix().lower()
    if any(k in low for k in EXCLUDE_KEYS):
        return True
    # results/_*.log and other underscore-prefixed run artefacts
    if rel.name.startswith("_") and rel.suffix.lower() in {".log", ".py", ".json"}:
        return True
    return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT.parent / "ssvr_tfjf_watermark.zip"))
    ap.add_argument("--root", default=str(ROOT))
    args = ap.parse_args()

    root = Path(args.root).resolve()
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    n = 0
    total = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(root)
            if should_skip(rel):
                continue
            if path.stat().st_size == 0:      # failed / empty artefact
                print(f"[zip] skip empty file: {rel.as_posix()}")
                continue
            arc = f"{root.name}/{rel.as_posix()}"
            z.write(path, arc)
            n += 1
            total += path.stat().st_size

        manual = newest_manual(root)
        if manual is not None:
            arc = f"{root.name}/docs/{MANUAL_CANON}"
            z.write(manual, arc)
            n += 1
            total += manual.stat().st_size
            print(f"[zip] manual -> docs/{MANUAL_CANON}  (from {manual.name})")
        else:
            print("[zip] !! 未找到操作手册 docx")

    with zipfile.ZipFile(out) as z:
        bad = z.testzip()
        names = z.namelist()

    print(f"[zip] {out}")
    print(f"[zip] files={n} raw={total / 1e6:.1f} MB archive={out.stat().st_size / 1e6:.1f} MB")
    print(f"[zip] integrity={'OK' if bad is None else 'BAD: ' + bad} entries={len(names)}")
    for key in ("README.md", "requirements.txt", "requirements-min.txt",
                "check_env.py", "verify_web.py", "start_demo.py",
                "docs/项目报告_合并版.docx", "docs/线下演示与部署操作手册.docx",
                "docs/SSVR-TFJF-语音水印复现汇报.pptx",
                "src/wm/baseline_dwt.py", "app/server.py",
                "results/baseline_compare.csv", "results/figures/baseline_compare.png",
                "deploy/docker-compose.yml"):
        hit = f"{root.name}/{key}"
        print(f"[zip]   {'OK  ' if hit in names else 'MISS'} {key}")


if __name__ == "__main__":
    main()
