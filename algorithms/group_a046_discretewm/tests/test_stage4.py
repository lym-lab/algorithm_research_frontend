from __future__ import annotations

from hashlib import sha256
from io import BytesIO
from pathlib import Path
import tarfile
import tempfile
import unittest
import wave

import numpy as np

from deploy.stage4.build_frontend import check_endpoint
from deploy.stage4.serve import create_release_app, normalize_allowed
from restore_frozen_libritts import restore, safe_relative, check_wav
from stage4.sync_qim import decode, dense_fallback, fixed, search
from watermark.baseline import _read_wav, embed
from test_pipeline import SOURCE


class FrozenRestoreTests(unittest.TestCase):
    def setUp(self):
        buffer=BytesIO()
        self.pcm=np.arange(120,dtype="<i2").tobytes()
        with wave.open(buffer,"wb") as stream:
            stream.setparams((1,2,24000,0,"NONE","not compressed"))
            stream.writeframes(self.pcm)
        self.blob=buffer.getvalue()
        sha=sha256(self.blob).hexdigest()
        self.record={"path":"clips/1/example.wav","speaker_id":"1","wav_sha256":sha,"source_sha256":sha,
                     "pcm_sha256":sha256(self.pcm).hexdigest(),"sample_rate":"24000","samples":"120"}

    def test_extract_exact_member_and_preserve_conflicting_existing_file(self):
        name="LibriTTS/test-clean/1/2/example.wav"
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            archive=root/"fixture.tar.gz"
            with tarfile.open(archive,"w:gz") as tar:
                first=tarfile.TarInfo("./"+name)
                first.size=len(self.blob)
                tar.addfile(first,BytesIO(self.blob))
            results,_=restore({name:self.record},archive,root)
            self.assertEqual(results[0]["status"],"restored")
            target=root/self.record["path"]
            self.assertEqual(check_wav(target.read_bytes(), self.record)["samples"],120)
            target.write_bytes(b"wrong")
            results,_=restore({name:self.record},archive,root)
            self.assertEqual(results[0]["status"],"existing_mismatch")
            self.assertEqual(target.read_bytes(),b"wrong")
            results,_=restore({name:self.record},archive,root,replace=True)
            self.assertEqual(results[0]["status"],"restored")
            self.assertEqual(target.read_bytes(),self.blob)

    def test_frozen_paths_and_pcm_metadata_are_checked(self):
        for name in ("../../escape.wav","/absolute.wav","C:\\file.wav","clips/../test.wav"):
            with self.assertRaises(ValueError):
                safe_relative(name)
        with self.assertRaises(ValueError):
            check_wav(self.blob,{**self.record,"samples":"121"})
        with self.assertRaises(ValueError):
            check_wav(self.blob,{**self.record,"pcm_sha256":"0"*64})


class SyncAndDeploymentTests(unittest.TestCase):
    def test_sync_recovers_saved_wav_with_no_true_offset_input(self):
        with tempfile.TemporaryDirectory() as directory:
            marked=Path(directory)/"marked.wav"
            wanted="10100101"
            embed(SOURCE,marked,wanted)
            signal=_read_wav(marked)
            cut=signal[2400:120000]
            self.assertIsNone(fixed(cut,8,.28)["verified_watermark"])
            self.assertEqual(decode(cut,8)["verified_watermark"],wanted)

    def test_dense_path_does_not_fabricate_bits_on_silence(self):
        # Short enough to reject all complete 32-bit packets before any DCT.
        blank=np.zeros(9600)
        phases=search(blank,32,.28)
        recovered=dense_fallback(blank,32,.28,phases,.90)
        self.assertIsNone(recovered["verified_watermark"])
        self.assertEqual(recovered["crc_qualified"],0)

    def test_frontend_endpoint_and_origin_validation(self):
        self.assertEqual(check_endpoint("https://a046.example/api/process"),"https://a046.example/api/process")
        self.assertEqual(check_endpoint("http://127.0.0.1:8000/api/process"),"http://127.0.0.1:8000/api/process")
        for value in ("http://remote.example/api/process","/api/process","https://a:b@example/api/process"):
            with self.assertRaises(ValueError):
                check_endpoint(value)
        with self.assertRaises(ValueError):
            normalize_allowed(["https://example/api"])

    def test_static_mode_and_cors_are_explicit(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)
            (path/"index.html").write_text("<html>built fixture</html>")
            app=create_release_app(path,["https://class.example"])
            with app.test_client() as c:
                with c.get("/") as response:
                    self.assertEqual(response.status_code,200)
                self.assertEqual(c.get("/readyz").json["cpu"],"ready")
                self.assertEqual(c.get("/api/missing").status_code,404)
                self.assertIsNone(c.get("/readyz",headers={"Origin":"https://other.example"}).headers.get("Access-Control-Allow-Origin"))
                self.assertEqual(c.get("/readyz",headers={"Origin":"https://class.example"}).headers["Access-Control-Allow-Origin"],
                                 "https://class.example")

if __name__=="__main__":
    unittest.main()
