"""Course HTTP bridge to the frozen Soundprint Lab CPU pipeline."""
import base64
import hashlib
import io
import json
import os
import re
import secrets
import sys
import traceback
from collections import OrderedDict
from email.parser import BytesParser
from email.policy import default
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

HERE = Path(__file__).resolve().parent
HOME = Path(os.environ.get("SOUNDPRINT_HOME", HERE / "runtime")).resolve()
ROOT = HOME / "outputs/local-demo"
if not (ROOT / "web/index.html").is_file():
    sys.exit("请解压运行包，并将 SOUNDPRINT_HOME 指向包含 outputs 的 runtime 目录。")
os.chdir(ROOT)
sys.path[:0] = [str(HERE / "core"), str(ROOT)]
os.environ["TORCH_HOME"] = str(ROOT / "assets/torch")
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.pop("SOUNDPRINT_GPU", None)
import server as lab
from PIL import Image, ImageDraw

STORE = OrderedDict()
MUTEX = Lock()
LIMIT = 12 * 1024 * 1024
ORIGIN = re.compile(r"http://(?:localhost|127\.0\.0\.1):[0-9]{1,5}")


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def evaluate(raw, params):
    check(isinstance(params, dict) and set(params) == {"profile", "message", "blend"}, "请检查参数字段")
    profile, msg, blend = (params[k] for k in ("profile", "message", "blend"))
    options = {f"{c}_{n}_{e}": (c, int(n), e) for n, group in lab.rounds().items()
               for c, epochs in group.items() for e in epochs}
    check(isinstance(profile, str) and profile in options, "该模型或轮次不可用")
    c, n, e = options[profile]
    check(isinstance(msg, str) and re.fullmatch("[01]{%d}" % n, msg), f"请填写 {n} 位二进制水印")
    check(blend in ("0.25", "1"), "请选择 25% 或 100%")
    check(0 < len(raw) <= LIMIT, "音频为空或超过 12 MB")
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "input.wav"
        path.write_bytes(raw)
        info = lab.sf.info(path)
        check(info.format in ("WAV", "WAVEX", "FLAC") and 1 <= info.channels <= 2
              and 8000 <= info.samplerate <= 96000 and 0 < info.duration <= 60,
              "需要 60 秒内、8–96 kHz 的单声道或双声道 WAV / FLAC")
        r = lab.process(path, c, msg, float(blend), e)
    r.pop("source")
    r.pop("spectra")
    marked = base64.b64decode(r.pop("marked"))
    compressed = base64.b64decode(r.pop("compressed"))
    bits = r["decoded"]
    hits = [sum(a == b for a, b in zip(msg, s)) for s in bits]
    fixed = [i+1 for i in range(n) if bits[1][i] != msg[i] == bits[2][i]]
    added = [i+1 for i in range(n) if bits[1][i] == msg[i] != bits[2][i]]
    r.update(input_sha256=hashlib.sha256(raw).hexdigest(), parameters=params,
             stages=["marked", "compressed", "restored", "extended"][:len(bits)],
             correct_bits=hits, ber=(n-hits[2])/n, exact=hits[2] == n,
             gain_pp=100*(hits[2]-hits[1])/n, fixed=fixed, added=added)
    image = Image.new("RGB", (930, 52+44*(len(bits)+1)), "#191e25")
    draw = ImageDraw.Draw(image)
    from PIL import ImageFont
    font = ImageFont.load_default(size=17)
    for i in range(n):
        draw.text((152+23*i, 12), str(i+1), font=font)
    for j, (label, seq) in enumerate(zip(["Target"] + r["stages"], [msg]+bits)):
        y = 48+j*44
        draw.text((14,y), label, font=font)
        for i, v in enumerate(seq):
            x = 150+23*i
            draw.rectangle((x,y-4,x+20,y+23), fill="#354559" if not j else
                           "#245644" if v == msg[i] else "#95432b")
            draw.text((x+5,y), v, font=font)
        draw.text((854,y), f"{([n]+hits)[j]}/{n}", font=font)
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    files = {"bits.png": ("image/png", "逐位比对", buf.getvalue()),
             "marked.wav": ("audio/wav", "嵌入水印", marked),
             "compressed.wav": ("audio/wav", "压缩后", compressed),
             "report.json": ("application/json", "逐位报告", json.dumps(r, indent=2).encode())}
    return files, f"单条正确位数 {hits[1]}/{n} → {hits[2]}/{n}，修正 {len(fixed)} 位，新增错误 {len(added)} 位"


class Handler(lab.Handler):
    def end_headers(self):
        origin = self.headers.get("Origin", "")
        if ORIGIN.fullmatch(origin):
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
        super().end_headers()

    def do_OPTIONS(self):
        self.reply(204, b"")

    def do_GET(self):
        if not self.path.startswith("/files/"):
            return super().do_GET()
        match = re.fullmatch(r"/files/([a-f0-9]{32})/([a-z]+[.][a-z]+)", self.path)
        if not match:
            return self.reply(404, {"error": "结果地址无效"})
        key, name = match.groups()
        with MUTEX:
            item = STORE.get(key, {}).get(name)
        if item:
            return self.reply(200, item[2], item[0])
        self.reply(404, {"error": "结果已过期"})

    def do_POST(self):
        if not ORIGIN.fullmatch(self.headers.get("Origin", "http://localhost:80")):
            return self.reply(403, {"error": "仅支持本地页面"})
        if self.path != "/process":
            return super().do_POST()
        if not lab.LOCK.acquire(False):
            return self.reply(409, {"error": "当前有任务运行，请稍后重试"})
        try:
            size = int(self.headers.get("Content-Length", "0"))
            check(0 < size <= LIMIT+65536, "上传请求为空或过大")
            ct = self.headers.get("Content-Type", "")
            check(ct.startswith("multipart/form-data") and not re.search(r"[\r\n]", ct), "请求格式错误")
            self.connection.settimeout(30)
            form = BytesParser(policy=default).parsebytes(
                ("Content-Type: "+ct+"\r\n\r\n").encode()+self.rfile.read(size))
            fields = {}
            for part in form.iter_parts():
                name = part.get_param("name", header="content-disposition")
                check(name not in fields and not part.is_multipart(), "字段重复或嵌套")
                fields[name] = part.get_payload(decode=True)
            check(set(fields) == {"audio","method_id","parameters"} and
                  fields["method_id"] == b"soundprint", "方法或素材字段不正确")
            files, summary = evaluate(fields["audio"], json.loads(fields["parameters"]))
            key = secrets.token_hex(16)
            with MUTEX:
                STORE[key] = files
                if len(STORE) > 16:
                    STORE.popitem(last=False)
            self.reply(200, dict(message=summary, artifacts=[
                dict(kind=mime.split("/")[0] if name != "report.json" else "json",
                     label=label, filename=name, url=f"/files/{key}/{name}")
                for name,(mime,label,_) in files.items()]))
        except (lab.sf.LibsndfileError, json.JSONDecodeError, UnicodeError):
            self.reply(400, {"error":"无法解析音频或参数"})
        except ValueError as exc:
            self.reply(400, {"error":str(exc)})
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass
        except Exception:
            traceback.print_exc()
            self.reply(500, {"error":"推理失败，请检查运行包、依赖和服务日志"})
        finally:
            lab.LOCK.release()


if __name__ == "__main__":
    print("Soundprint Lab http://127.0.0.1:18768", lab.rounds(), flush=True)
    lab.ThreadingHTTPServer(("127.0.0.1",18768),Handler).serve_forever()
