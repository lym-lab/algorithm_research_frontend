"""Path helpers shared by the experiment scripts.

The manifest written by ``scripts/prepare_data.py`` uses ``os.path.join``, so a
manifest generated on Windows contains backslashes (``data\\thchs30\\wav\\a.wav``)
and is relative to the project root.  Reading such a manifest on Linux/macOS
fails silently because ``soundfile`` cannot open the path.  ``resolve_audio_path``
normalises the separators and falls back to the project root, which makes a
manifest portable across platforms.
"""

from __future__ import annotations

from pathlib import Path

# src/wm/paths.py -> parents[0]=src/wm, [1]=src, [2]=project root
ROOT = Path(__file__).resolve().parents[2]


def resolve_audio_path(token: str) -> Path:
    """Resolve one manifest entry to an existing path when possible.

    Order: as written (absolute or relative to the CWD) -> relative to the
    project root.  The token is returned unchanged when nothing matches, so the
    caller still reports a readable error.
    """
    raw = token.strip().replace("\\", "/")
    if not raw:
        return Path(raw)
    p = Path(raw)
    if p.exists():
        return p
    cand = ROOT / p
    if cand.exists():
        return cand
    return p
