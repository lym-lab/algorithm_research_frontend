import io
import subprocess
import sys
import unittest
from queue import Queue
from threading import Thread

from experiments.stage7_independent import IndependentLite


class IndependentWorkerLifecycleTest(unittest.TestCase):
    def worker(self, code):
        backend = object.__new__(IndependentLite)
        backend.log = io.StringIO()
        backend.sequence = 0
        backend.messages = Queue()
        process = subprocess.Popen([sys.executable, '-c', code], stdin=subprocess.PIPE,
                                   stdout=subprocess.PIPE, text=True, encoding='utf-8')
        backend.process = process
        backend.reader = Thread(target=backend._read_worker, args=(process.stdout,), daemon=True)
        backend.reader.start()
        self.addCleanup(backend.close)
        return backend, process

    def test_abnormal_exit_closes_pipes(self):
        backend, process = self.worker('raise SystemExit(7)')
        with self.assertRaisesRegex(RuntimeError, 'exited before returning'):
            backend._receive()
        self.assertIsNone(backend.process)
        self.assertTrue(process.stdin.closed and process.stdout.closed)
        self.assertIn('"event": "stop"', backend.log.getvalue())

    def test_normal_close_reaps_worker_and_closes_pipes(self):
        backend, process = self.worker('import sys; sys.stdin.read()')
        backend.close()
        backend.close()
        self.assertEqual(process.returncode, 0)
        self.assertTrue(process.stdin.closed and process.stdout.closed)