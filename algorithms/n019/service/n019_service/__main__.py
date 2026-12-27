from __future__ import annotations

import os

import uvicorn


def main() -> None:
    uvicorn.run(
        "n019_service.app:app",
        host=os.environ.get("N019_BIND_HOST", "0.0.0.0"),
        port=int(os.environ.get("N019_BIND_PORT", "8000")),
        workers=1,
        proxy_headers=True,
        forwarded_allow_ips="*",
        log_level=os.environ.get("N019_LOG_LEVEL", "info"),
    )


if __name__ == "__main__":
    main()
