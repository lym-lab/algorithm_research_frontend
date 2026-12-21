from pathlib import Path
import unittest

from fastapi.testclient import TestClient

from n047.mp3 import frames
from n047.web import MAX_BYTES, create_app


SOURCE = Path('upstream/MP3tamperdetection/classic15.mp3')
HEADERS = {'Content-Type': 'audio/mpeg'}


class WebTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raw = SOURCE.read_bytes()
        cls.source = raw[:next(frame.end for index, frame in enumerate(frames(raw)) if index == 35)]

    def test_audio_roundtrip(self):
        with TestClient(create_app(b'A' * 32)) as client:
            self.assertEqual(client.get('/healthz').status_code, 200)
            self.assertIn('MP3 内容保护实验', client.get('/standalone/').text)
            base = client.post('/api/detect', content=self.source, headers=HEADERS)
            self.assertEqual(base.json()['status'], 'unverified')
            encoded = client.post('/api/protect', content=self.source, headers=HEADERS)
            self.assertEqual(encoded.status_code, 200, encoded.text[:200] if encoded.status_code != 200 else '')
            self.assertEqual(encoded.headers['content-type'], 'audio/mpeg')
            protected = encoded.content
            result = client.post('/api/detect', content=protected, headers=HEADERS).json()
            self.assertEqual(result['status'], 'intact')
            self.assertEqual(result['watermark_ber'], 0)
            self.assertEqual(result['frames_verified'], int(encoded.headers['x-n047-watermarked-frames']))
            altered = bytearray(protected)
            changed_frame = list(frames(protected))[12]
            position = changed_frame.carriers[0]
            altered[position // 8] ^= 128 >> (position % 8)
            result = client.post('/api/detect', content=bytes(altered), headers=HEADERS).json()
            self.assertEqual(result['status'], 'changed')
            self.assertEqual(result['intervals'][0]['frame_start'], 12)

        with TestClient(create_app(b'B' * 32)) as client:
            result = client.post('/api/detect', content=protected, headers=HEADERS).json()
            self.assertEqual(result['reason'], 'registration_authentication_failed')

    def test_upload_validation(self):
        with TestClient(create_app(b'A' * 32)) as client:
            self.assertEqual(client.post('/api/protect', content=b'x', headers=HEADERS).status_code, 422)
            self.assertEqual(client.post('/api/detect', content=b'', headers=HEADERS).status_code, 422)
            wrong_headers = {'Content-Type': 'text/plain'}
            self.assertEqual(client.post('/api/detect', content=b'x', headers=wrong_headers).status_code, 415)
            too_large = {**HEADERS, 'Content-Length': str(MAX_BYTES + 1)}
            self.assertEqual(client.post('/api/protect', content=b'x', headers=too_large).status_code, 413)

    def test_course_multipart_and_artifacts(self):
        with TestClient(create_app(b'A' * 32)) as client:
            def course_request(audio, operation):
                return client.post('/api/course/n047', data={
                    'method_id': 'n047_mp3', 'parameters': '{"operation":"' + operation + '"}',
                }, files={'audio': ('sample.mp3', audio, 'audio/mpeg')})

            protected = course_request(self.source, 'protect')
            self.assertEqual(protected.status_code, 200)
            audio, report = protected.json()['artifacts']
            self.assertEqual(audio['kind'], 'audio')
            download = client.get(audio['url'])
            self.assertEqual(download.headers['content-type'], 'audio/mpeg')
            self.assertEqual(client.get(audio['url'], headers={'Range': 'bytes=0-127'}).status_code, 206)
            self.assertGreater(client.get(report['url']).json()['watermarked_frames'], 0)
            detect = course_request(download.content, 'detect')
            self.assertEqual(detect.status_code, 200)
            result = client.get(detect.json()['artifacts'][0]['url']).json()
            self.assertEqual(result['status'], 'intact')
            self.assertEqual(result['watermark_ber'], 0)
            rejected = course_request(self.source, 'invalid')
            self.assertEqual(rejected.status_code, 422)
            self.assertIn('error', rejected.json())


if __name__ == '__main__':
    unittest.main()
