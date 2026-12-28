"""自动化验收。直接请求 Flask 接口，实际调用本地模型，并复算交付的统计量。"""
import base64
import csv
import io
import json
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from app import app, guard, DEVICE
from privacy import metrics, WEIGHTS
from watermark import CONDITIONS

R = Path(__file__).resolve().parent
FILE = R/"samples/1089-134686-0000.wav"
BITS = "1100010000100110"


def unpack(file):
    return base64.b64decode(file["url"].split(",", 1)[1], validate=True)


def fixture(samples, rate=16000, fmt="WAV"):
    buffer = io.BytesIO()
    sf.write(buffer,samples,rate,format=fmt)
    return buffer.getvalue()


class Verification(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def post(self, raw=None, status=200, **form):
        data = dict(method="latent", mode="embed", bits=BITS, attack="clean")
        data.update(form)
        data["file"] = (io.BytesIO(FILE.read_bytes() if raw is None else raw), "speech.wav")
        with self.client.post("/api/run",data=data) as response:
            try:
                obj = response.json
                self.assertEqual(response.status_code,status,obj.get("error"))
                return obj
            finally:
                response.request.environ["wsgi.input"].close()

    def test_service(self):
        cfg = self.client.get("/api/info").json
        print("device",cfg["device"])
        self.assertTrue(cfg["ready"])
        with self.client.get("/") as r:
            self.assertIn("音频内容保护实验台",r.text)
        for sample in cfg["samples"]:
            with self.client.get(sample["url"]) as f:
                self.assertEqual(sf.info(io.BytesIO(f.data)).duration,9)

    def test_blind_readback(self):
        self.assertFalse(self.post(mode="detect",bits="")["detected"])
        data = self.post()
        self.assertEqual(data["decoded_bits"], BITS)
        audio = unpack(data["files"][0])
        self.assertEqual(sf.info(io.BytesIO(audio)).duration,9)
        blind = self.post(audio, mode="detect",bits="")
        self.assertEqual(blind["decoded_bits"],BITS)
        self.assertEqual(blind["score"], data["score"])
        wrong = self.post(audio,mode="detect",bits="0100010000100110")
        self.assertEqual(wrong["matched_bits"],15)
        self.assertEqual(json.loads(unpack(wrong["files"][-1]))["matched_bits"],15)

    def test_encodec(self):
        a,b=self.post(attack="ec6"),self.post(attack="ec6")
        self.assertEqual(unpack(a["files"][1]),unpack(b["files"][1]))
        self.assertEqual(a["score"],b["score"])
        self.assertEqual(a["decoded_bits"],BITS)
        self.assertEqual(a["score"],self.post(unpack(a["files"][1]),mode="detect")["score"])

    def test_all_conditions(self):
        for name in CONDITIONS:
            if name in ("clean","ec6"):
                continue
            r=self.post(attack=name)
            self.assertEqual(len(r["files"]),3)
            self.assertEqual(sf.info(io.BytesIO(unpack(r["files"][1]))).duration,9)
            self.assertEqual(r["detected"],r["score"]>r["threshold"])
            self.assertEqual(bool(r["decoded_bits"]),r["detected"])

    def test_privacy(self):
        for depth in (4,5,6):
            r = self.post(method="porcupine",depth=str(depth))
            self.assertEqual(len(r["code"]),depth)
            self.assertEqual(int(r["code"],2),r["index"])
            self.assertEqual(json.loads(unpack(r["files"][0]))["index"],r["index"])
            self.assertFalse(any(t["audio"] for t in r["files"]))
            for s in r["chart"]["series"]:
                self.assertEqual(len(s["values"]),2**depth)
                self.assertEqual(sum(s["values"]),1024)
            if depth==5:
                self.assertEqual(r["code"],"01010")

    def test_formats_and_short_files(self):
        x=sf.read(FILE,dtype="float32")[0][:48000]
        for fmt in ("WAV","MP3","OGG","FLAC"):
            r=self.post(fixture(np.stack([x,x],axis=1), 24000,fmt),mode="detect",bits="")
            self.assertAlmostEqual(r["duration_s"],2,places=2)
        tail=self.post(fixture(np.tile(x,2),24000))
        self.assertEqual(len(tail["windows"]),1)
        self.assertEqual(sf.info(io.BytesIO(unpack(tail["files"][0]))).duration,4)

    def test_bad_inputs(self):
        for options in [dict(method="other"),dict(mode="bogus"),dict(bits="1"*17),
                        dict(mode="detect",attack="ec3"),dict(attack="ec0"),
                        dict(method="porcupine",depth="11")]:
            self.post(status=400,**options)
        for f in (b"bad file",fixture(np.zeros(16000)),fixture(np.ones(1000)),
                  fixture(np.ones(16000*31)),fixture(np.ones((16000,3)))):
            self.post(f,status=400)
        self.post(b"X"*(12*1024*1024+1),status=413)
        self.post(status=413,**{f"a{i}":"x" for i in range(16)})
        with guard:
            self.post(status=429)

    def test_result_tables(self):
        def table(n):
            with (R/"results"/(n+".csv")).open(encoding="utf-8-sig") as f:
                return list(csv.DictReader(f))
        details = table("watermark")
        self.assertEqual(len(details),1280)
        for line in details:
            e=sum(a!=b for a,b in zip(line["message"],line["decoded"]))
            self.assertEqual(e,int(line["errors"]))
            self.assertEqual(int(line["full"]), int(e==0 and line["tp"]=="1"))
        summary=table("watermark_summary")
        self.assertEqual(len(summary),24)
        for row in summary:
            g=row["group"]
            picked=[r for r in details if r["condition"]==row["condition"] and
                    (r["window"]==g or (g=="windows" and r["window"]!="pooled"))]
            self.assertEqual(len(picked),int(row["n"]))
            for k,rate in (("full","fma"),("tp","tpr"),("fp","fpr"),("errors","bit_acc")):
                total=sum(int(r[k]) for r in picked)
                self.assertEqual(int(row[k]),total)
                v=total/len(picked)
                self.assertAlmostEqual(float(row[rate]),v if k!="errors" else 1-v/16)
        rows=table("privacy")
        self.assertEqual(len(rows),45)
        with np.load(WEIGHTS/"calibration.npz",allow_pickle=False) as ref:
            for r in rows:
                counts=np.array(json.loads(r["counts"]))
                self.assertEqual(counts.sum(),1024)
                for k,v in metrics(counts).items():
                    if v is None:
                        self.assertEqual(r[k],"")
                    else:
                        self.assertAlmostEqual(float(r[k]),v,places=6)
                if r["run"]=="1":
                    np.testing.assert_array_equal(counts, ref[r["method"]+"_"+r["bits"]])


if __name__ == "__main__":
    unittest.main(verbosity=2)
