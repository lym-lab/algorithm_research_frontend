"""Single GPU semaphore shared by all adapters."""
from __future__ import annotations

import threading

GPU_LOCK = threading.Lock()