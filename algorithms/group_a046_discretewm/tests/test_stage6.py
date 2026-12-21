import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from service import create_app
from test_pipeline import SOURCE
import test_stage3


class ModelRoleHttpTest(unittest.TestCase):
    def test_missing_and_invalid_smoke_hash_never_fall_back(self):
        with tempfile.TemporaryDirectory() as directory, create_app().test_client() as client:
            checkpoint = Path(directory) / 'smoke.pt'
            checkpoint.write_bytes(b'fixture: never deserialize')
            with patch.dict('os.environ', {'A046_SMOKE_CHECKPOINT_PATH': str(checkpoint),
                                         'A046_SMOKE_CHECKPOINT_SHA256': 'bad'}):
                with test_stage3.StageThreeHttpTest.post(client, SOURCE.read_bytes(),
                        {'backend': 'discretewm_lite_smoke'}) as response:
                    self.assertEqual(response.status_code, 503)
            digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            with patch.dict('os.environ', {'A046_CHECKPOINT_PATH': str(checkpoint),
                                         'A046_CHECKPOINT_SHA256': digest, 'A046_MODEL_REVISION': 'reviewed'}):
                with patch('service.Lite') as model:
                    model.return_value.checkpoint_metadata.side_effect = ValueError('Stage1 is not formal')
                    with test_stage3.StageThreeHttpTest.post(client, SOURCE.read_bytes(),
                            {'backend': 'discretewm_lite'}) as response:
                        self.assertEqual(response.status_code, 503)
                    model.return_value.checkpoint_metadata.assert_called_once_with('formal')