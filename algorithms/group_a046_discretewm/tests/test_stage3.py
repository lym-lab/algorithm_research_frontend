from concurrent.futures import ThreadPoolExecutor
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from contextlib import closing
from werkzeug.test import EnvironBuilder

import numpy as np

from experiments import attacks
from experiments.backends import create_backend
from experiments.run import decode_metrics, get_segment, payloads, write_rows
from experiments.summarize import cluster_interval
from service import METHOD_ID, UPLOAD_LIMIT, create_app
import test_pipeline
from watermark import extract
from watermark.baseline import SAMPLE_RATE, _read_wav, _write_wav


class ProtocolTest(unittest.TestCase):
    def test_applicable_attacks_keep_explicit_pcm_rates_and_lengths(self):
        source = test_pipeline.SOURCE
        with tempfile.TemporaryDirectory() as temporary:
            marked = Path(temporary) / "audio.wav"
            samples = _read_wav(source)[:SAMPLE_RATE]
            _write_wav(marked, samples)
            output = marked.with_name("after.wav")
            for name in (*attacks.PAPER, "gaussian20", "pcm8", "sample_suppress", "pink", "crop100ms"):
                with self.subTest(attack=name):
                    attack = attacks.plan(name, 4123)
                    path, record = attacks.apply(attack, marked, output, samples)
                    self.assertEqual(record["after_hz"], SAMPLE_RATE)
                    self.assertEqual(record["after_samples"], len(_read_wav(path)))
                    self.assertEqual(record["before_samples"], SAMPLE_RATE)
                    if name == "gaussian20":
                        self.assertAlmostEqual(record["measured_noise_snr_db"], 20, delta=.05)
                    if name == "crop100ms":
                        self.assertEqual(record["after_samples"], 21600)
                    if name.startswith("resample"):
                        self.assertEqual(record["intermediate_hz"], 12000 if name.endswith("half") else 48000)

    def test_reproducible_one_second_crop_and_payloads(self):
        signal = np.arange(4*SAMPLE_RATE)
        audio, offset = get_segment(signal, 1, 987)
        self.assertEqual(len(audio), 24000)
        self.assertEqual(int(audio[0]), offset)
        self.assertTrue(np.array_equal(audio, get_segment(signal, 1, 987)[0]))
        sample = list(payloads(1234, "clip", 8, 1, 5, True))
        self.assertEqual(sample, list(payloads(1234, "clip", 8, 1, 5, True)))
        self.assertEqual(len({trial[3] for trial in sample[:5]}), 5)
        self.assertEqual([trial[3] for trial in sample[5:]], ["00000000", "11111111", "01010101"])

    def test_packet_failure_and_erasure_are_separate_from_candidate_ber(self):
        result = {"watermark": "?0110000", "candidate_bits": "10110000", "valid": False}
        output = decode_metrics(result, "10110000", 8, False, True)
        self.assertEqual(output["candidate_ber"], 0)
        self.assertEqual(output["complete_recovery"], 0)
        self.assertEqual(output["loss_missing_as_error"], .125)
        self.assertEqual(output["erasure_rate"], .125)

    def test_capacity_failures_have_rows_and_do_not_abort(self):
        source = test_pipeline.SOURCE
        clip = {"sample":"real", "speaker_id":"1", "split":"test", "official_subset":"test-clean",
                "source_path":"example.wav"}
        config = {"name":"test", "backend":"baseline", "duration_s":[0.5], "seed":40,
                  "pesq":False, "payload_bits":[8,16,32], "random_payloads":2, "special":False,
                  "attacks":["clean","unmarked"]}
        with tempfile.TemporaryDirectory() as work:
            result_path = Path(work)/"out.csv"
            result = write_rows(config, [(source,clip)], {.28:create_backend("baseline", .28)},result_path)
            with result_path.open(encoding="utf-8-sig",newline="") as stream:
                rows = list(csv.DictReader(stream))
        self.assertEqual(result["rows"], 9)
        self.assertEqual({r["status"] for r in rows if r["bits"]=="16"}, {"unsupported_payload"})
        self.assertEqual({r["status"] for r in rows if r["bits"]=="32"}, {"capacity_short"})

    def test_independent_extended_width_reads_real_wav_without_changing_baseline(self):
        raw = test_pipeline.SOURCE
        bits = "0011001100110011"
        with tempfile.TemporaryDirectory() as work:
            output = Path(work) / "marked.wav"
            extended = create_backend("qim_extended", .28)
            saved = extended.embed(raw, output, bits, 42, len(_read_wav(raw)))
            self.assertTrue(saved["pcm16_verified"])
            self.assertEqual(extended.extract(output, 16, 42)["verified_watermark"], bits)
            with self.assertRaises(ValueError):
                extract(output, 16)

    def test_missing_lite_and_wavmark_weights_raise(self):
        for name in ("discretewm_lite", "wavmark"):
            with self.subTest(backend=name), self.assertRaises(FileNotFoundError):
                create_backend(name, None, "nonexistent.pt")

    def test_bootstrap_resamples_speakers_as_groups(self):
        rows = [{"official_subset":"test-clean","speaker_id":p,"outcome":str(v)}
                for p,v in [("first",0)]*10+[("second",1)]*10]
        self.assertEqual(cluster_interval(rows,"outcome"), (0,1))
        self.assertEqual(cluster_interval(rows[:10],"outcome"), (None,None))


class StageThreeHttpTest(unittest.TestCase):
    @staticmethod
    def post(client, raw, params):
        with closing(EnvironBuilder(path="/api/process", method="POST", data={
            "method_id": METHOD_ID, "input_file": (io.BytesIO(raw), "input.wav"),
            "parameters": json.dumps(params),
        })) as builder:
            environ = builder.get_environ()
            with environ["wsgi.input"]:
                return client.open(environ, buffered=True)

    def test_robustness_reports_actual_crop_failure_and_artifacts(self):
        app = create_app()
        with app.test_client() as client:
            self.assertEqual(client.get("/healthz").json["backends"]["baseline"],"available")
            response = self.post(client,test_pipeline.SOURCE.read_bytes(),{"operation":"robustness","attack":"crop100ms"})
            self.assertEqual(response.status_code,200,response.json)
            artifacts = {row["filename"]:row["url"] for row in response.json["artifacts"]}
            self.assertEqual(set(artifacts),{"original.wav","watermarked.wav","distorted.wav","report.json"})
            with client.get(artifacts["report.json"]) as report:
                robustness=report.json["robustness"]
            self.assertEqual(robustness["attack"]["before_samples"]-robustness["attack"]["after_samples"],2400)
            self.assertEqual(robustness["metrics"]["complete_recovery"],0)
            self.assertIn("decoded_bits",robustness["metrics"])

    def test_large_upload_and_parallel_requests_are_isolated(self):
        app=create_app()
        raw=test_pipeline.SOURCE.read_bytes()
        with app.test_client() as client:
            response=self.post(client,b"0"*(UPLOAD_LIMIT+65537),{})
            self.assertEqual(response.status_code,413)
        def job(bits):
            with app.test_client() as client:
                response=self.post(client,raw,{"watermark":bits})
                self.assertEqual(response.status_code,200,response.json)
                target=next(item["url"] for item in response.json["artifacts"] if item["kind"]=="audio")
                with client.get(target) as result:
                    output=result.data
                with tempfile.TemporaryDirectory() as work:
                    path=Path(work)/"separate-process-input.wav"
                    path.write_bytes(output)
                    self.assertEqual(extract(path,8)["verified_watermark"],bits)
                return target
        with ThreadPoolExecutor(max_workers=2) as pool:
            self.assertEqual(len(set(pool.map(job,("10100101","01011010")))),2)


if __name__ == "__main__":
    unittest.main()
