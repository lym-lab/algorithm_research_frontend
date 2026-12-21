import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from service import create_app
from test_pipeline import SOURCE
import test_stage3
from watermark.baseline import _read_wav, _write_wav, embed


class StageFiveHttpTest(unittest.TestCase):
    def post(self, client, audio, params):
        return test_stage3.StageThreeHttpTest.post(client, audio, params)

    def test_sync_mode_recovers_cropped_pcm_and_bounded_requests(self):
        with tempfile.TemporaryDirectory() as directory, create_app().test_client() as client:
            root = Path(directory)
            marked = root/'marked.wav'
            crop = root/'cropped.wav'
            embed(SOURCE, marked, '10100101')
            _write_wav(crop, _read_wav(marked)[2400:120000])
            for mode in ('coarse','dense'):
                params = {'operation':'sync_extract','sync_mode':mode,'bit_length':8,'strength':.28}
                with self.post(client, crop.read_bytes(), params) as response:
                    self.assertEqual(response.status_code, 200, response.json)
                    url = response.json['artifacts'][0]['url']
                with client.get(url) as result:
                    self.assertEqual(result.json['verified_watermark'], '10100101')
                    self.assertGreater(result.json['search_ms'], 0)
            with self.post(client, SOURCE.read_bytes(), {'operation':'sync_extract','bit_length':8}) as response:
                self.assertEqual(response.status_code, 400)
            _write_wav(crop, np.zeros(9600))
            with self.post(client,crop.read_bytes(),{'operation':'sync_extract','bit_length':32,'sync_mode':'dense'}) as response:
                self.assertEqual(response.status_code,200)
                url=response.json['artifacts'][0]['url']
            with client.get(url) as result:
                self.assertFalse(result.json['valid'])
                self.assertIsNone(result.json['verified_watermark'])

    def test_model_selector_rejects_unavailable_without_baseline_fallback(self):
        with patch.dict('os.environ', {'A046_CHECKPOINT_PATH':''}), create_app().test_client() as client:
            for operation in ('embed_extract','extract'):
                with self.post(client, SOURCE.read_bytes(),{'backend':'discretewm_lite','operation':operation,'strength':.28}) as response:
                    self.assertEqual(response.status_code,503)
                    self.assertIn('权重',response.json['error'])
            with self.post(client, SOURCE.read_bytes(),{'backend':'discretewm_lite','operation':'sync_extract'}) as response:
                self.assertEqual(response.status_code,400)
