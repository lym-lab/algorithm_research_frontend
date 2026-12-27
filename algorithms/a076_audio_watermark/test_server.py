"""Local HTTP transport regression; does not run additional algorithm experiments."""
import http.client
import json
import threading
import unittest
from unittest.mock import patch

import server


class UploadTimeoutTest(unittest.TestCase):
    def test_incomplete_upload_times_out_and_releases_processing_lock(self):
        httpd = server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        connection = http.client.HTTPConnection("127.0.0.1", httpd.server_port, timeout=5)
        try:
            with patch.object(server, "UPLOAD_TIMEOUT_SECONDS", 0.1):
                connection.putrequest("POST", "/process")
                connection.putheader("Content-Type", "multipart/form-data; boundary=test")
                connection.putheader("Content-Length", "100")
                connection.endheaders(b"x")
                response = connection.getresponse()
                self.assertEqual(response.status, 408)
                self.assertIn("error", json.loads(response.read()))
            # The handler completes asynchronously after sending the response.
            self.assertTrue(server.LOCK.acquire(timeout=2))
            server.LOCK.release()
        finally:
            connection.close()
            httpd.shutdown()
            httpd.server_close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
