#!/usr/bin/env bash
set -euo pipefail
VCTK_URL=${VCTK_URL:-https://datashare.is.ed.ac.uk/bitstream/handle/10283/3443/VCTK-Corpus-0.92.zip}
DATA_ROOT=${DATA_ROOT:-/data}
REMOVE_ZIP=${REMOVE_ZIP:-0}
mkdir -p "$DATA_ROOT"
DATA_ROOT=$(cd "$DATA_ROOT" && pwd -P)
dest="$DATA_ROOT/VCTK-Corpus-0.92"
archive="$dest.zip"

if [[ ! -e "$dest" && ! -L "$dest" ]]; then
    if [[ ! -s "$archive" ]] || ! python3 -c 'import sys, zipfile; sys.exit(not zipfile.is_zipfile(sys.argv[1]))' "$archive"; then
        if ! command -v curl >/dev/null || ! curl -L -C - --fail --retry 3 -o "$archive" "$VCTK_URL"; then
            command -v wget >/dev/null || { echo "Download failed. Install wget or retry with curl." >&2; exit 1; }
            wget -c -O "$archive" "$VCTK_URL"
        fi
    fi
fi

python3 - "$archive" "$dest" <<'PY'
import stat
import sys
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

archive, dest = map(Path, sys.argv[1:])
audio = "wav48_silence_trimmed"

def verify(root):
    speakers = [p for p in (root / audio).glob("p*") if p.is_dir()]
    count = sum(f.is_file() for p in speakers for f in p.glob("*.flac"))
    if not speakers or not count:
        raise SystemExit(f"No speaker directories with FLAC files in {root / audio}. Check the dataset before retrying.")
    print(f"Verified {len(speakers)} speakers and {count} FLAC files.")

if dest.is_symlink():
    raise SystemExit(f"Refusing symlink: {dest}")
if dest.exists():
    verify(dest)
else:
    # Stage on the same filesystem. Publish only a complete, verified extraction.
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp, zipfile.ZipFile(archive) as z:
        stage = Path(tmp)
        for entry in z.infolist():
            path = PurePosixPath(entry.filename)
            if (path.is_absolute() or ".." in path.parts or "\\" in entry.filename
                    or stat.S_ISLNK(entry.external_attr >> 16)):
                raise SystemExit(f"Unsafe ZIP entry: {entry.filename}")
        z.extractall(stage)
        roots = [p.parent for p in stage.rglob(audio) if p.is_dir() and "__MACOSX" not in p.parts]
        if len(roots) != 1:
            raise SystemExit(f"Expected one {audio} directory, found {len(roots)}.")
        verify(roots[0])
        roots[0].rename(dest)
PY
if [[ "$REMOVE_ZIP" == 1 ]]; then
    rm -f -- "$archive"
fi
printf 'bash scripts/run_train_t4.sh --data-root %q\n' "$dest/wav48_silence_trimmed"
