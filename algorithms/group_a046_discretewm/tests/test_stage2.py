import csv
from inspect import Parameter, signature
from io import BytesIO
from pathlib import Path
from shutil import which
import subprocess
import sys
import tarfile
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
import wave

import numpy as np

from evaluate import Clip, load_manifest, run_evaluation
from prepare_libritts import ArchiveDownload, pcm16_wav, prepare, speaker_splits
from quality import WidebandPESQ
from service import create_app
import test_pipeline

SOURCE = test_pipeline.SOURCE
from watermark import ModelContractError, ModelUnavailableError, WatermarkPipeline, embed, extract
from watermark import baseline

BITS = "00101010"


def make_wav(rate, seconds):
    stream = BytesIO()
    time = np.arange(round(rate * seconds)) / rate
    signal = (4096 * np.sin(time * 2 * np.pi * 220)).astype("<i2")
    with wave.open(stream, "wb") as output:
        output.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        output.writeframes(signal.tobytes())
    return stream.getvalue()


class UnifiedApiTest(unittest.TestCase):
    def test_frozen_signatures_match_member_a_contract(self):
        self.assertEqual(list(signature(embed).parameters),
                         ["input_path", "output_path", "watermark", "seed", "position_mode", "checkpoint_path"])
        self.assertEqual(list(signature(extract).parameters),
                         ["input_path", "bit_length", "seed", "position_mode", "checkpoint_path"])
        self.assertIs(signature(extract).parameters["bit_length"].default, Parameter.empty)
        for invoke in (embed, extract, WatermarkPipeline().embed, WatermarkPipeline().extract):
            params = signature(invoke).parameters
            for name, default in (("seed", 42), ("position_mode", "fixed"), ("checkpoint_path", None)):
                self.assertEqual(params[name].default, default)
                self.assertIs(params[name].kind, Parameter.KEYWORD_ONLY)

    def test_fixed_baseline_keeps_original_audio_schedule_and_ignores_seed_and_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / "first.wav"
            second = Path(directory) / "new" / "second.wav"
            embed(SOURCE, first, BITS)
            written = embed(SOURCE, second, BITS, seed=46, position_mode="fixed", checkpoint_path="absent.pt")
            recovered = extract(second, 8, seed=81)
            self.assertEqual(first.read_bytes(), second.read_bytes())
            self.assertTrue(written["pcm16_verified"])
            self.assertEqual(written["sample_rate"], 24000)
            self.assertGreater(written["duration_sec"], 0)
            self.assertEqual(written["position_mode"], "fixed")
            self.assertFalse(recovered["seed_applied"])
            self.assertIsNone(recovered["detected"])
            self.assertIsNone(recovered["confidence"])
            self.assertEqual(recovered["watermark"], BITS)
            self.assertEqual(recovered["verified_watermark"], BITS)

    def test_baseline_uses_protocol_exception_types_and_unknown_bits(self):
        with self.assertRaises(NotImplementedError):
            extract(SOURCE, 8, position_mode="localized")
        with self.assertRaises(NotImplementedError):
            extract(SOURCE, 8, position_mode="random")
        for length in (0, True, 3):
            with self.subTest(length=length), self.assertRaises(ValueError):
                extract(SOURCE, length)
        with self.assertRaises(ValueError):
            extract(SOURCE, 8, seed=True)
        with self.assertRaises(ValueError):
            extract(None, 8)
        with self.assertRaises(ValueError):
            embed(SOURCE, "", BITS)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "silence.wav"
            with self.assertRaises(FileNotFoundError):
                extract(path, 8)
            with self.assertRaises(ValueError):
                embed(SOURCE, path, "12")
            baseline._write_wav(path, np.zeros(2 * baseline.SAMPLE_RATE))
            result = extract(path, 8)
            self.assertEqual(result["watermark"], "????????")
            self.assertEqual(result["candidate_bits"], "00000000")
            self.assertFalse(result["valid"])
            self.assertIsNone(result["verified_watermark"])
            self.assertFalse(result["checksum_match"])

    def test_saved_wav_corruption_does_not_publish_or_replace_output(self):
        original_writer = baseline._write_wav

        def corrupt(path, data):
            original_writer(path, data)
            # Valid RIFF header, truncated sample data.
            path.write_bytes(path.read_bytes()[:-3])

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "old.wav"
            output.write_bytes(b"unchanged")
            with patch.object(baseline, "_write_wav", side_effect=corrupt):
                with self.assertRaisesRegex(ValueError, "文件头"):
                    embed(SOURCE, output, BITS)
            self.assertEqual(output.read_bytes(), b"unchanged")
            self.assertEqual(list(output.parent.iterdir()), [output])

    def test_saved_wav_with_same_length_but_wrong_payload_is_rejected(self):
        original_writer = baseline._write_wav

        def replace_samples(path, data):
            original_writer(path, np.zeros_like(data))

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "new.wav"
            with patch.object(baseline, "_write_wav", side_effect=replace_samples):
                with self.assertRaisesRegex(ValueError, "保存后的 WAV"):
                    embed(SOURCE, output, BITS)
            self.assertFalse(output.exists())
            self.assertEqual(list(output.parent.iterdir()), [])

    def test_model_missing_checkpoint_and_missing_package_do_not_run_baseline(self):
        pipeline = WatermarkPipeline("discretewm_lite")
        with tempfile.TemporaryDirectory() as directory, patch.object(baseline, "extract") as fallback:
            checkpoint = Path(directory) / "weights.pt"
            with self.assertRaisesRegex(FileNotFoundError, "checkpoint_path"):
                pipeline.extract(SOURCE, 8)
            with self.assertRaisesRegex(FileNotFoundError, "权重文件不存在"):
                pipeline.extract(SOURCE, 8, checkpoint_path=checkpoint)
            checkpoint.touch()
            with patch("watermark.api.import_module", side_effect=ModuleNotFoundError("discretewm_lite")) as load:
                with self.assertRaisesRegex(ModelUnavailableError, "无法导入"):
                    pipeline.extract(SOURCE, 8, checkpoint_path=checkpoint)
            load.assert_called_once_with("discretewm_lite.api")
            fallback.assert_not_called()

    def test_model_hook_forwards_parameters_and_checks_the_written_file(self):
        calls = []

        def model_embed(source, output, bits, **options):
            calls.append(("embed", options))
            report = baseline.embed(source, output, bits)
            return {"output_path": output, "sample_rate": 24000, "bit_length": len(bits),
                    "duration_sec": report["duration_seconds"], "position_mode": options["position_mode"]}

        def model_extract(source, length, **options):
            calls.append(("extract", options))
            return {"watermark": baseline.extract(source, length)["decoded_bits"],
                    "bit_length": length, "position_mode": options["position_mode"], "confidence": None}

        # A test double exercises the hook against a real WAV. It supplies no model evidence.
        api = SimpleNamespace(embed=model_embed, extract=model_extract)
        pipeline = WatermarkPipeline("discretewm_lite")
        with tempfile.TemporaryDirectory() as directory, patch("watermark.api.import_module", return_value=api):
            output, checkpoint = (Path(directory) / name for name in ("marked.wav", "weights.pt"))
            checkpoint.touch()
            options = {"checkpoint_path": str(checkpoint), "position_mode": "localized", "seed": 7}
            report = pipeline.embed(SOURCE, output, BITS, **options)
            self.assertEqual(calls, [("embed", options), ("extract", options)])
            self.assertEqual(report["watermark"], BITS)
            self.assertIsNone(report["detected"])
            self.assertEqual(report["output_path"], str(output))
            self.assertTrue(report["pcm16_verified"])

            def prediction(_source, length, **options):
                return {"watermark": "01?10", "bit_length": length,
                        "position_mode": options["position_mode"], "confidence": 0.6}

            api.extract = prediction
            result = pipeline.extract(output, 5, checkpoint_path=checkpoint)
            self.assertEqual((result["watermark"], result["confidence"]), ("01?10", 0.6))
            self.assertIsNone(result["valid"])
            self.assertIsNone(result["detected"])

            api.extract = lambda *a, **kw: {"valid": True}
            with self.assertRaisesRegex(ModelContractError, "协议不符"):
                pipeline.extract(output, 8, checkpoint_path=checkpoint)
            api.extract = lambda _path, length, **kw: {
                "bit_length": length, "position_mode": kw["position_mode"],
                "watermark": "00000000", "confidence": 0.95,
            }
            contents = output.read_bytes()
            with self.assertRaisesRegex(ValueError, "预期水印"):
                pipeline.embed(SOURCE, output, BITS, **options)
            self.assertEqual(output.read_bytes(), contents)

    def test_cli_extracts_in_a_separate_process(self):
        with tempfile.TemporaryDirectory() as directory:
            for bits in (BITS, "00000000101001011111000011000011"):
                output = Path(directory) / f"{len(bits)}.wav"
                subprocess.run(
                    [sys.executable, "-m", "watermark", "embed", str(SOURCE), str(output), bits,
                     "--seed", "46", "--position-mode", "fixed"],
                    check=True, capture_output=True,
                )
                response = subprocess.run(
                    [sys.executable, "-m", "watermark", "extract", str(output),
                     "--bit-length", str(len(bits)), "--seed", "7"],
                    check=True, capture_output=True, text=True,
                )
                self.assertIn(f'"verified_watermark": "{bits}"', response.stdout)

    def test_flask_handles_backend_selection_without_user_checkpoint_paths(self):
        session = test_pipeline.HttpTest()
        session.client = create_app().test_client()
        session.origin = "http://127.0.0.1:5173"
        raw = SOURCE.read_bytes()
        with patch.dict("os.environ", {"A046_CHECKPOINT_PATH": ""}):
            with self.assertLogs(session.client.application.logger, level="WARNING"):
                failed = session.post_audio(raw, '{"backend":"discretewm_lite"}')
        self.assertEqual(failed.status_code, 503)
        self.assertIn("DiscreteWM Lite", failed.json["error"])
        blocked = session.post_audio(raw, '{"checkpoint_path":"weights.pt"}')
        self.assertEqual(blocked.status_code, 400)
        accepted = session.post_audio(raw, '{"seed":46,"position_mode":"fixed"}')
        self.assertEqual(accepted.status_code, 200)
        report = next(item for item in accepted.json["artifacts"] if item["kind"] == "json")
        with session.client.get(report["url"]) as metadata:
            self.assertFalse(metadata.json["seed_applied"])
            self.assertTrue(metadata.json["pcm16_verified"])
            self.assertNotIn("output_path", metadata.json)
        with patch.object(WatermarkPipeline, "embed", side_effect=RuntimeError("stub backend failure")):
            with self.assertLogs(session.client.application.logger, level="ERROR"):
                unexpected = session.post_audio(raw, "{}")
        self.assertEqual(unexpected.status_code, 500)
        self.assertTrue(unexpected.is_json)


class DataAndEvaluationTest(unittest.TestCase):
    def test_range_download_retries_transient_http_error_without_shifting_offset(self):
        class Response(BytesIO):
            status = 206
            headers = {"Content-Range": "bytes 0-3/4", "ETag": '"same-archive"'}

        download = ArchiveDownload("https://example.org/archive", 100)
        response = Response(b"test")
        unavailable = HTTPError(download.url, 503, "Service Unavailable", {}, None)
        with patch("prepare_libritts.urlopen", side_effect=[unavailable, response]) as open_url:
            with patch("prepare_libritts.time.sleep"):
                self.assertEqual(download.read(2), b"te")
                self.assertEqual(download.read(2), b"st")
                self.assertEqual(download.read(2), b"")
        self.assertEqual([call.args[0].get_header("Range") for call in open_url.call_args_list],
                         ["bytes=0-99", "bytes=0-99"])
        download.close()

    def test_prepare_manifest_ignores_links_and_excludes_stage1_speakers(self):
        data = make_wav(24_000, 0.8)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / "source.tar.gz"
            with tarfile.open(archive, "w:gz") as target:
                for speaker in ("198", "111", "222", "333", "444"):
                    name = f"LibriTTS/dev-clean/{speaker}/123/{speaker}_123_000001_000001.wav"
                    entry = tarfile.TarInfo(name)
                    entry.size = len(data)
                    target.addfile(entry, BytesIO(data))
                link = tarfile.TarInfo("LibriTTS/dev-clean/111/123/111_123_000002_000002.wav")
                link.type = tarfile.SYMTYPE
                link.linkname = "/not-a-wav"
                target.addfile(link)
            metadata = prepare(root / "out", archive=archive, speakers=4, clips_per_speaker=1, min_seconds=0.5)
            manifest = root / "out" / "manifest.csv"
            clips = load_manifest(manifest)
            self.assertEqual(metadata["selected_clips"], 4)
            self.assertEqual({clip.speaker_id for clip in clips}, {"111", "222", "333", "444"})
            self.assertEqual({clip.split for clip in clips}, {"train", "val", "test"})
            self.assertEqual(len(load_manifest(manifest, "test")), 1)
            self.assertTrue(all(clip.path.is_file() for clip in clips))

    def test_speaker_split_is_reproducible_and_leakage_is_rejected(self):
        speakers = [str(key) for key in range(10)]
        first = speaker_splits(speakers, 46)
        self.assertEqual(first, speaker_splits(reversed(speakers), 46))
        self.assertEqual(list(first.values()).count("train"), 6)
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "manifest.csv"
            manifest.write_text("path,speaker_id,split\na.wav,01,train\nb.wav,01,test\n")
            with self.assertRaisesRegex(ValueError, "多个数据集"):
                load_manifest(manifest)

    @unittest.skipUnless(which("ffmpeg"), "FFmpeg is required for format conversion")
    def test_audio_conversion_outputs_seekable_pcm16_wav(self):
        data, duration = pcm16_wav(make_wav(16_000, 0.8))
        with wave.open(BytesIO(data), "rb") as converted:
            self.assertEqual(converted.getframerate(), 24_000)
            self.assertEqual(converted.getsampwidth(), 2)
            self.assertEqual(converted.getnframes(), 19200)
        self.assertEqual(duration, 0.8)

    def test_evaluation_logs_missing_file_bad_embed_and_failed_attack_then_continues(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            silent = root / "silent.wav"
            baseline._write_wav(silent, np.zeros(2 * baseline.SAMPLE_RATE))
            inputs = [Clip(root / "missing.wav", "missing", "missing.wav", "1", "train"), silent, SOURCE]
            error = subprocess.CalledProcessError(1, ["ffmpeg"], stderr=b"encoder unavailable")
            with patch("evaluate._roundtrip_attack", side_effect=error):
                rows = list(run_evaluation(
                    inputs, [0.28], 1, root, conditions=("clean", "mp3_64kbps", "unmarked_control"),
                ))
        kind = {(row["sample"], row["bits"], row["condition"]): row for row in rows}
        self.assertEqual(len(rows), 18)
        self.assertEqual(kind["missing", 8, "clean"]["failure_stage"], "read_source")
        self.assertEqual(kind["missing", 8, "clean"]["speaker_id"], "1")
        self.assertEqual(kind["silent", 32, "clean"]["failure_stage"], "embed")
        self.assertEqual(kind["silent", 32, "unmarked_control"]["status"], "ok")
        self.assertEqual(kind["input", 8, "clean"]["payload_recovered"], 1)
        self.assertEqual(kind["input", 8, "mp3_64kbps"]["failure_stage"], "attack")
        self.assertIn("encoder unavailable", kind["input", 8, "mp3_64kbps"]["error_message"])

    def test_optional_pesq_reports_unavailable_and_disabled_explicitly(self):
        signal = np.ones(24_000)
        with patch.dict(sys.modules, {"pesq": None}):
            quality = WidebandPESQ(True)
        self.assertEqual(quality.compare(signal, signal)[0], "unavailable")
        self.assertEqual(WidebandPESQ(False).compare(signal, signal), ("not_requested", "", ""))

    def test_optional_pesq_measures_real_audio_when_installed(self):
        quality = WidebandPESQ(True)
        if quality.score is None:
            self.skipTest(quality.unavailable)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "marked.wav"
            embed(SOURCE, output, BITS)
            status, score, error = quality.compare(baseline._read_wav(SOURCE), baseline._read_wav(output))
            self.assertEqual(status, "ok", error)
            self.assertTrue(0.0 < score < 4.7)

    def test_plot_compares_saved_bits(self):
        try:
            from plot_comparison import draw_comparison
        except ModuleNotFoundError as exc:
            if exc.name != "matplotlib":
                raise
            self.skipTest("Matplotlib is optional")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            marked, plot = root / "marked.wav", root / "plot.png"
            embed(SOURCE, marked, BITS)
            result = draw_comparison(SOURCE, marked, "10101010", plot)
            self.assertEqual(result["watermark"], BITS)
            self.assertTrue(plot.read_bytes().startswith(b"\x89PNG"))
            with plot.with_suffix(".bits.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 8)
            self.assertEqual([row["bit_index"] for row in rows if row["match"] == "0"], ["1"])


if __name__ == "__main__":
    unittest.main()
