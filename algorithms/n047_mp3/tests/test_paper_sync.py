from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from fastapi.testclient import TestClient
import numpy as np

from n047.paper_sync import (
    WINDOW, encode_with_parity, envelope, estimate_cut, estimate_padding, read_coordinates,
    recover_payload, run_ffmpeg,
)
from n047.web import create_app


class SyncTests(unittest.TestCase):
    def test_recovery_requires_valid_payload_and_digest(self):
        payload = bytes(range(210))
        key = {'payload_bytes': len(payload), 'payload_sha256': sha256(payload).hexdigest()}
        bits = [int(b) for byte in encode_with_parity(payload) for b in f'{byte:08b}']
        bits[:64] = [None] * 64
        bits[-1] ^= 1
        result = recover_payload(bits, key, 'test')
        self.assertEqual(result.data, payload)
        self.assertEqual(result.erasure_bytes, 8)
        self.assertIsNone(recover_payload(bits, dict(key, payload_sha256='invalid'), 'test'))
        self.assertIsNone(recover_payload([None] * len(bits), key, 'test'))

    def test_shift_at_granule_boundary(self):
        frames = [SimpleNamespace(channels=2, long_signs={(3, 1): 1}),
                  SimpleNamespace(channels=2, long_signs={(1, 1): 0})]
        self.assertEqual(list(read_coordinates(frames, [(0, 3, 1), (1, 3, 2)], 1)), [0, None])
        self.assertEqual(list(read_coordinates(frames, [(1, 1, 1), (0, 0, 2)], -1)), [1, None])

    def test_single_cut_and_padding(self):
        pcm = np.random.default_rng(47).normal(size=(120 * WINDOW, 2))
        key = {'samples': len(pcm), 'head_rms': envelope(pcm), 'tail_rms': envelope(pcm[::-1])}
        at = 45 * WINDOW
        edited = np.concatenate((pcm[:at], pcm[at+7*WINDOW:]))
        self.assertEqual(estimate_cut(edited, key), at)
        self.assertEqual(estimate_padding(edited, key, at), 0)
        self.assertEqual(estimate_padding(np.pad(edited, ((0, 9), (0, 0))), key, at), 9)

    def test_course_calibration_and_reencode(self):
        import shutil
        with TestClient(create_app(b'A' * 32)) as client, TemporaryDirectory() as tmp:
            def post(data, operation, code=''):
                params = {'operation': operation, 'experiment_id': code}
                return client.post('/api/course/n047', data={
                    'method_id': 'n047_mp3', 'parameters': json.dumps(params),
                }, files={'audio': ('../../source.mp3', data, 'audio/mpeg')})

            def download(response, index):
                self.assertEqual(response.status_code, 200, response.text[:256])
                return client.get(response.json()['artifacts'][index]['url'])

            ffmpeg = shutil.which('ffmpeg')
            if not ffmpeg:
                from imageio_ffmpeg import get_ffmpeg_exe
                ffmpeg = get_ffmpeg_exe()
            clip = Path(tmp) / 'clip.mp3'
            run_ffmpeg(ffmpeg, '-i', 'upstream/MP3tamperdetection/classic15.mp3',
                       '-t', '6', '-c:a', 'libmp3lame', '-b:a', '128k', clip)
            source = clip.read_bytes()
            self.assertEqual(post(source, 'experiment_detect').status_code, 422)
            self.assertEqual(post(source, 'experiment_detect', 'missing').status_code, 404)
            for mode in ('paper_protect', 'sync_protect'):
                result = post(source, mode)
                audio = download(result, 0).content
                code = download(result, 1).json()['experiment_id']
                self.assertEqual(client.get(f'/api/course/artifacts/{code}/calibration.key').status_code, 404)
                verified = download(post(audio, 'experiment_detect', code), 0).json()
                self.assertEqual(verified['status'], 'intact')
                if mode == 'paper_protect':
                    self.assertEqual(verified['nc'], 1.0)
                else:
                    marked = Path(tmp) / 'marked.mp3'
                    marked.write_bytes(audio)
                    recode = Path(tmp) / 'recode.mp3'
                    run_ffmpeg(ffmpeg, '-i', marked, '-c:a', 'libmp3lame', '-b:a', '128k', recode)
                    response = post(recode.read_bytes(), 'experiment_detect', code)
                    report = download(response, 0).json()
                    self.assertEqual(report['status'], 'intact', str(report))
                    self.assertEqual(report['recovery'], 'spectral_coordinates')
