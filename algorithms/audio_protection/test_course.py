"""课程 HTTP 协议、结果回读、边界条件和跨域检查。执行本文件会调用真实模型。"""
import io
import json
import time
import unittest
from pathlib import Path

from werkzeug.datastructures import MultiDict

from app import app, guard, torch
from course_api import LATENT, PRIVATE, Results

ROOT = Path(__file__).resolve().parent
WAV = (ROOT / "samples/1089-134686-0000.wav").read_bytes()
URL = "/api/course/process"
ORIGIN = "http://127.0.0.1:5173"
BITS = "1100010000100110"


class CourseTest(unittest.TestCase):
    def setUp(self):
        self.client=app.test_client()

    def submit(self, method, values, raw=WAV, status=200, origin=ORIGIN, extra=False):
        payload=MultiDict([("method_id",method),
                           ("parameters",json.dumps(values) if not isinstance(values,str) else values),
                           ("input_file",(io.BytesIO(raw),"demo.wav"))])
        if extra:
            payload.add("input_file",(io.BytesIO(raw),"other.wav"))
        with self.client.post(URL,headers={"Origin":origin},data=payload) as r:
            try:
                self.assertEqual(r.status_code,status,r.json)
                if origin==ORIGIN:
                    self.assertEqual(r.headers["Access-Control-Allow-Origin"],origin)
                else:
                    self.assertNotIn("Access-Control-Allow-Origin",r.headers)
                if status!=200:
                    self.assertTrue(r.json["error"])
                    return
                self.assertGreaterEqual(len(r.json["artifacts"]),1)
                self.assertLessEqual(len(r.json["artifacts"]),20)
                return r.json["artifacts"]
            finally:
                r.request.environ["wsgi.input"].close()

    def get(self, entry):
        with self.client.get(entry["url"],headers={"Origin":ORIGIN}) as reply:
            self.assertEqual(reply.status_code,200)
            self.assertEqual(reply.headers["Access-Control-Allow-Origin"],ORIGIN)
            self.assertIn("no-store",reply.headers["Cache-Control"])
            if entry["kind"]=="json":
                return reply.json
            self.assertEqual(reply.mimetype,"audio/wav")
            self.assertEqual(reply.data[:4],b"RIFF")
            return reply.data

    def test_embed_download_and_detect(self):
        items=self.submit(LATENT,dict(mode="embed",bits=BITS,attack="ec6"))
        self.assertEqual([x["filename"] for x in items],["marked.wav","ec6.wav","latent.json"])
        _,audio,info=map(self.get,items)
        self.assertEqual(info["decoded_bits"],BITS)
        with self.client.get(items[1]["url"],headers={"Range":"bytes=0-15","Origin":ORIGIN}) as part:
            self.assertEqual(part.status_code,206)
            self.assertEqual(part.data,audio[:16])
        blind=self.submit(LATENT,dict(mode="detect",attack="clean"),audio)
        self.assertEqual(len(blind),1)
        result=self.get(blind[0])
        self.assertIsNone(result["original_bits"])
        self.assertEqual(result["decoded_bits"],BITS)
        self.assertEqual(result["score"],info["score"])
        negative=self.submit(LATENT,dict(mode="detect",attack="clean"))
        self.assertFalse(self.get(negative[0])["detected"])

    def test_privacy_depth(self):
        for depth in "456":
            code, report=self.submit(PRIVATE,dict(depth=depth))
            a,b=self.get(code),self.get(report)
            self.assertEqual(a["index"],b["index"])
            self.assertEqual(len(a["code"]),int(depth))
            self.assertEqual(a["bits"],int(depth))
            if depth=="5":
                self.assertEqual(a["code"],"01010")

    def test_alternating_methods(self):
        params=dict(mode="embed",bits=BITS,attack="ec6")
        before=self.submit(LATENT,params)
        settings=(torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32)
        self.submit(PRIVATE,dict(depth="5"))
        self.assertEqual(settings,(torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32))
        after=self.submit(LATENT,params)
        self.assertEqual(self.get(before[1]),self.get(after[1]))
        self.assertEqual(self.get(after[2])["decoded_bits"],BITS)

    def test_validation(self):
        for m,p in [(LATENT,{}),(LATENT,dict(mode="embed",attack="clean",bits="no")),
                    (LATENT,dict(mode="detect",attack="ec6")),(LATENT,"not json"),
                    (LATENT,[]),(PRIVATE,{"depth":"7"}),(PRIVATE,{"depth":5}),
                    (PRIVATE,{"depth":"4","mode":"embed"}),("unknown",{})]:
            self.submit(m,p,status=400)
        self.submit(PRIVATE,{"depth":"5"},raw=b"bad",status=400)
        self.submit(PRIVATE,{"depth":"5"},extra=True,status=400)
        with self.client.post(URL,data={"depth":"4"}) as bad:
            self.assertEqual(bad.status_code,400)
        with guard:
            self.submit(PRIVATE,{"depth":"4"},status=429)

    def test_origin_and_missing(self):
        self.submit(PRIVATE,{"depth":"4"},status=403,origin="https://unknown.invalid")
        with self.client.options(URL,headers={"Origin":ORIGIN}) as opt:
            self.assertIn("POST",opt.headers["Access-Control-Allow-Methods"])
        with self.client.get("/api/course/results/missing/notfound.wav") as missing:
            self.assertEqual(missing.status_code,404)

    def test_cache_expiry_and_eviction(self):
        cache=Results(seconds=.08,capacity=1)
        files=[dict(name="x.json",label="JSON",audio=False,url="data:application/json;base64,e30=")]
        first=cache.put(files)[0]["url"].split("/")[-2]
        second=cache.put(files)[0]["url"].split("/")[-2]
        self.assertIsNone(cache.get(first,"x.json"))
        self.assertEqual(cache.get(second,"x.json")[0],b"{}")
        time.sleep(.12)
        self.assertIsNone(cache.get(second,"x.json"))


if __name__=="__main__":
    unittest.main(verbosity=2)
