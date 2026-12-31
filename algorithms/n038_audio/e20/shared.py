"""Resolve the existing V4/V5 sources, including the double folder created by Windows unzip."""
from pathlib import Path
import os
import sys

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
slim = REPO / "N038-V4-V5"
options = [slim / "e20", slim / "N038-V4-V5/e20", REPO / "e20"]
matches = [path for path in options if all((path / f).is_file() for f in
           ("network.py", "core.py", "codec4.py", "codec5.py", "demo20/carrier.wav"))]
if len(matches) != 1:
    raise RuntimeError("Expected one N038-V4-V5/e20 source directory beside algorithms/")
BASE = matches[0]
sys.path.insert(1, str(BASE))
import n038
n038.__path__.append(str(HERE / "n038"))
