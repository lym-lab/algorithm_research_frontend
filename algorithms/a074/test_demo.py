"""HTTP integration check. A temporary random checkpoint exercises file handling."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from urllib.request import urlopen, Request

import torch
import soundfile as sf
from audio_data import synth
from model import Watermark


class DemoCheck(unittest.TestCase):
    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp)/"in.wav"
            sf.write(file, synth(1,8001,"cpu").flatten().numpy(),44100)
            model = Path(tmp)/"tmp.pt"
            torch.save(dict(config=dict(samples=4000,synthetic=True),
                            step=0,net=Watermark().state_dict()), model)
            child = subprocess.Popen([sys.executable, str(Path(__file__).with_name("demo.py")),
                                      str(model), "--port", "0"], stdout=subprocess.PIPE,text=True)
            try:
                url = child.stdout.readline().strip()
                with urlopen(url+"info",timeout=15) as r:
                    self.assertTrue(json.load(r)["synthetic"])
                with urlopen(url+"chords.wav",timeout=15) as r:
                    self.assertEqual(r.read(4), b"RIFF")
                headers = {"X-A074":"1","X-Bits":"01"*50}
                with urlopen(Request(url+"embed",file.read_bytes(),headers),timeout=30) as r:
                    data = r.read()
                    self.assertEqual(data[:4], b"RIFF")
                    recovered = r.headers["X-Recovered"]
                    self.assertEqual(len(recovered),100)
                with urlopen(Request(url+"extract",data,{"X-A074":"1"}),timeout=30) as r:
                    self.assertEqual(json.load(r)["bits"], recovered)
            finally:
                child.terminate()
                child.wait()
                child.stdout.close()
