"""Launch FastAPI backend server for local testing or Huawei Cloud deployment."""
import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import uvicorn


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run("src.service.api:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
