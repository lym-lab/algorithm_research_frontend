import unittest
from service import create_app
from test_pipeline import SOURCE
import test_stage3


class SubmissionHTTPContractTest(unittest.TestCase):
    def test_server_rejects_out_of_contract_model_parameters(self):
        cases = [
            {"backend": "discretewm_lite", "watermark": "101"},
            {"backend": "discretewm_lite", "operation": "extract", "bit_length": 16},
            {"backend": "discretewm_lite_diagnostic", "position_mode": "invalid"},
            {"backend": "baseline", "position_mode": "localized"},
            {"backend": "baseline", "operation": "extract", "bit_length": "9"},
        ]
        with create_app().test_client() as client:
            for params in cases:
                with self.subTest(params=params):
                    with test_stage3.StageThreeHttpTest.post(client, SOURCE.read_bytes(), params) as response:
                        self.assertEqual(response.status_code, 400)
                        self.assertIn("error", response.json)
