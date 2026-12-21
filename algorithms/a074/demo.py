"""Local-only demo. Uploaded audio stays in memory."""
import argparse
import io
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import webbrowser
import compare
import fade_frame
import sync_frame

import torch
import soundfile as sf

from audio import load, process, bitstring, parse_bits
from audio_data import read, metrics
from model import RATE

PAGE = Path(__file__).with_name("index.html").read_bytes()


SAMPLE = Path(__file__).parent / 'data/fma2200/validation/001893.mp3'
LAB = Path(__file__).with_name("compare.html")


class Handler(BaseHTTPRequestHandler):
    def reply(self, data, mime="application/json", status=200):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control","no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/" and n==sync_frame.N:
            self.reply(LAB.read_bytes(),"text/html; charset=utf-8")
        elif self.path == "/sample.wav" and SAMPLE.is_file():
            self.reply(compare.wav(compare.frame(read(SAMPLE))),"audio/wav")
        elif self.path in ("/","/classic"):
            self.reply(PAGE, "text/html; charset=utf-8")
        elif self.path == "/chords.wav":
            self.reply(Path(__file__).with_name("chords.wav").read_bytes(), "audio/wav")
        elif self.path == "/info":
            self.reply(json.dumps(dict(samples=n, device=args.device,
                                       synthetic=synthetic, step=step, sample=SAMPLE.is_file())).encode())
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path not in ("/embed", "/extract", "/compare", "/blind") or self.headers.get("X-A074")!="1":
            self.send_error(400)
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 16*1024**2:
                raise ValueError("Limit 16 MiB")
            buf = io.BytesIO(self.rfile.read(size))
            info = sf.info(buf)
            if not (0 < info.duration <= (30.05 if info.format == "MP3" else 30) and info.channels <= 2 and
                    8000 <= info.samplerate <= 96000):
                raise ValueError("Use mono/stereo audio, 8-96 kHz, up to 30 s")
            buf.seek(0)
            x = read(buf).to(args.device)
            if self.path in ("/compare","/blind"):
                if n!=sync_frame.N:
                    raise ValueError("Use a 500000-sample checkpoint")
                if self.path=="/blind":
                    pred,lag,profile=fade_frame.extract(net,compare.frame(x))
                    result=dict(bits=bitstring(pred),lag=lag,profile=profile)
                else:
                    msg=parse_bits(self.headers.get("X-Bits",""),args.device)
                    result=compare.compare(net,x,msg,int(self.headers.get("X-Lag","0")),
                                           self.headers.get("X-Fade","clean"),self.headers.get("X-Order","last"))
                self.reply(json.dumps(result).encode())
                return
            if self.path == "/extract":
                result = dict(bits=bitstring(process(net,n,x)), short=x.size(-1)<n)
                self.reply(json.dumps(result).encode())
                return
            msg = parse_bits(self.headers.get("X-Bits",""),args.device)
            y = process(net,n,x,msg)
            wav = io.BytesIO()
            sf.write(wav, y.flatten().numpy(), RATE, format="WAV", subtype="PCM_16")
            wav.seek(0)
            stored = read(wav).to(args.device)
            pred = process(net,n,stored)
            self.send_response(200)
            self.send_header("X-Recovered",bitstring(pred))
            self.send_header("X-SNR",str(round(metrics(x,stored,msg,pred)["snr_db"],2)))
            self.send_header("X-Short",str(int(x.size(-1)<n)))
            self.send_header("Content-Type","audio/wav")
            self.send_header("Content-Length",str(len(wav.getvalue())))
            self.end_headers()
            self.wfile.write(wav.getvalue())
        except (ValueError, RuntimeError, sf.LibsndfileError) as exc:
            self.reply(json.dumps(dict(error=str(exc))).encode(), status=400)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("--device", default="cpu")
    p.add_argument("--port", type=int, default=8074)
    p.add_argument("--open", action="store_true")
    args = p.parse_args()
    if args.device=="auto": args.device="cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(4)
    net, n = load(args.checkpoint, args.device)
    meta = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    synthetic, step = meta["config"]["synthetic"], meta["step"]
    del meta
    server = HTTPServer(("127.0.0.1", args.port), Handler)
    url = f"http://127.0.0.1:{server.server_port}/"
    print(url, flush=True)
    if args.open:
        webbrowser.open(url)
    server.serve_forever()
