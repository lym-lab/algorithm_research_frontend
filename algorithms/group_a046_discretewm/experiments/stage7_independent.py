"""Run the existing formal evaluator with a separate, stdout-JSON WAV decoder."""

from __future__ import annotations

from file_hash import file_digest
import json
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys
from threading import Thread

from . import run
from .backends import Lite, TrialUnavailable


def emit(record):
    sys.stdout.write(json.dumps(record) + "\n")
    sys.stdout.flush()


def extract_worker(checkpoint, mode):
    backend = Lite(checkpoint, mode)
    emit({"ready": True, "pid": os.getpid()})
    for line in sys.stdin:
        path, width, seed = json.loads(line)
        try:
            with Path(path).open("rb") as f:
                digest = file_digest(f, "sha256").hexdigest()
            result = backend.extract(path, width, seed)
            emit({"result": result, "wav_sha256": digest})
        except (OSError, ValueError, RuntimeError, ImportError, NotImplementedError) as exc:
            emit({"error": f"{type(exc).__name__}: {exc}", "status": getattr(exc, "status", None)})


class IndependentLite(Lite):
    def __init__(self, checkpoint, mode, log):
        super().__init__(checkpoint, mode)
        self.log = log
        self.process = None
        self.reader = None
        self.messages = Queue()
        self.sequence = 0

    def _record(self, **record):
        self.log.write(json.dumps(record) + "\n")
        self.log.flush()

    def _receive(self):
        try:
            value = self.messages.get(timeout=45)
        except Empty as exc:
            self._stop(abort=True)
            raise RuntimeError("Independent decoder timed out after 45 seconds") from exc
        if value is None:
            code = self.process.poll() if self.process else None
            self._stop(abort=True)
            raise RuntimeError(f"Independent decoder exited before returning a result (exit={code})")
        try:
            response = json.loads(value)
        except (TypeError, ValueError) as exc:
            self._stop(abort=True)
            raise RuntimeError("Independent decoder returned invalid JSON") from exc
        if not isinstance(response, dict):
            self._stop(abort=True)
            raise RuntimeError("Independent decoder response must be an object")
        return response

    def _read_worker(self, stdout):
        try:
            for line in stdout:
                self.messages.put(line)
        finally:
            self.messages.put(None)

    def checkpoint_metadata(self, role):
        if role != "formal":
            raise ValueError("This Stage 7 entry requires --checkpoint-role formal.")
        meta = super().checkpoint_metadata(role)
        self.process = subprocess.Popen(
            [sys.executable, "-m", __name__ if __name__ != "__main__" else "experiments.stage7_independent",
             "--extract-worker", self.checkpoint, self.mode],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8",
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )
        self.reader = Thread(target=self._read_worker, args=(self.process.stdout,), daemon=True)
        self.reader.start()
        try:
            response = self._receive()
            worker_pid = response.get("pid")
            if (response.get("ready") is not True or type(worker_pid) is not int
                    or worker_pid <= 0 or worker_pid == os.getpid() or self.process.poll() is not None
                    or (os.name != "nt" and worker_pid != self.process.pid)):
                raise RuntimeError("Independent decoder returned invalid process metadata.")
        except Exception:
            self._stop(abort=True)
            raise
        self._record(event="start", embedder_pid=os.getpid(), extractor_pid=worker_pid,
                     launcher_pid=self.process.pid, mode=self.mode)
        return meta

    def extract(self, source, length, seed):
        if self.process is None or self.process.poll() is not None:
            raise RuntimeError("Independent decoder not running.")
        self.sequence += 1
        request = [str(Path(source).resolve()), length, seed]
        try:
            self.process.stdin.write(json.dumps(request) + "\n")
            self.process.stdin.flush()
            response = self._receive()
        except (OSError, RuntimeError) as exc:
            self._record(event="extract", sequence=self.sequence, input=Path(source).name,
                         bits=length, seed=seed, error=str(exc))
            self._stop(abort=True)
            raise RuntimeError(f"Independent decoder request failed: {exc}") from exc
        self._record(event="extract", sequence=self.sequence, input=Path(source).name,
                     bits=length, seed=seed, wav_sha256=response.get("wav_sha256"),
                     error=response.get("error"))
        if "error" in response:
            if response.get("status"):
                raise TrialUnavailable(response["status"], response["error"])
            raise RuntimeError(response["error"])
        return response["result"]

    def _stop(self, abort=False):
        if self.process is None:
            return
        process, self.process = self.process, None
        try:
            if process.stdin:
                try:
                    process.stdin.close()
                except OSError:
                    pass  # A terminated worker may already have closed the pipe.
            try:
                status = process.wait(timeout=2 if abort else 8)
            except subprocess.TimeoutExpired:
                # On Windows a venv launcher may own a child Python process.
                if os.name == "nt" and process.poll() is None:
                    subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                                   capture_output=True, timeout=10, check=False)
                if process.poll() is None:
                    process.kill()
                status = process.wait(timeout=8)
        finally:
            if self.reader:
                self.reader.join(timeout=8)
                self.reader = None
            if process.stdout:
                process.stdout.close()
        self._record(event="stop", exit_code=status, requests=self.sequence)

    def close(self):
        self._stop()


def main(argv):
    if argv and argv[0] == "--extract-worker":
        extract_worker(Path(argv[1]), argv[2])
        return 0
    # All trial generation, WAV embedding, distortions and metrics stay in the frozen runner.
    if not argv or argv[0] in ("-h", "--help"):
        return run.main(argv)
    log_path = Path(os.environ["STAGE7_WORKER_LOG"])
    backends = []
    with log_path.open("w", encoding="utf-8") as log:
        def factory(name, strength, checkpoint, position_mode):
            if name != "discretewm_lite":
                raise ValueError("Stage 7 evaluates the formal Member A model.")
            backend = IndependentLite(checkpoint, position_mode, log)
            backends.append(backend)
            return backend
        try:
            return run.main(argv, backend_factory=factory)
        finally:
            for backend in backends:
                backend.close()


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
