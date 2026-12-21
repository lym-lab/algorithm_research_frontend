"""Exercise release HTTP, including the actual result URL and returned WAV format."""
from __future__ import annotations

import argparse
from io import BytesIO
import json
from pathlib import Path
import ssl
from urllib.parse import urljoin
from urllib.request import Request,urlopen
from uuid import uuid4
import wave


def run(base, wav, cafile=None, origin=None):
    ctx=ssl.create_default_context(cafile=cafile)
    context_headers={"Origin":origin} if origin else {}
    def request(path, data=None, headers=None):
        target=urljoin(base.rstrip("/")+"/",path)
        return urlopen(Request(target,data=data,headers=context_headers | (headers or {})),context=ctx,timeout=20)
    with request("/readyz") as response:
        ready=json.load(response)
    if ready.get("cpu")!="ready":
        raise ValueError("CPU readiness failed.")
    boundary=uuid4().hex
    body=[]
    for key,value in (("method_id","group_a046_discretewm"),
                      ("parameters",json.dumps({"operation":"embed_extract","watermark":"10100101"}))):
        body.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n'.encode())
    body.append(f'--{boundary}\r\nContent-Disposition: form-data; name="input_file"; filename="sample.wav"\r\n'
                'Content-Type: audio/wav\r\n\r\n'.encode())
    body.extend([wav.read_bytes(),f"\r\n--{boundary}--\r\n".encode()])
    with request("/api/process",b"".join(body),{"Content-Type":f"multipart/form-data; boundary={boundary}"}) as response:
        payload=json.load(response)
        if origin and response.headers.get("Access-Control-Allow-Origin")!=origin:
            raise ValueError("Missing expected CORS response.")
    files={item["kind"]:item["url"] for item in payload["artifacts"]}
    with request(files["audio"]) as response:
        with wave.open(BytesIO(response.read()),"rb") as content:
            if (content.getframerate(),content.getnchannels(),content.getsampwidth())!=(24000,1,2):
                raise ValueError("Unexpected PCM format from download.")
    with request(files["json"]) as response:
        result=json.load(response)
    if result.get("watermark")!="10100101":
        raise ValueError("Result JSON does not match embedded payload.")
    return {"status":"passed","ready":ready,"audio":files["audio"],"json":files["json"]}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",required=True)
    p.add_argument("--wav",type=Path,required=True)
    p.add_argument("--cafile")
    p.add_argument("--origin")
    a=p.parse_args()
    print(json.dumps(run(a.base,a.wav,a.cafile,a.origin),ensure_ascii=False))
