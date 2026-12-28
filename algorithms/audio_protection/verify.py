"""只向本机课程服务提交随包的公开样例，核对真实响应、分段试听和盲检。"""
from http.client import HTTPConnection
import json
import os
import re
import secrets
from urllib.parse import urlsplit

ORIGIN = os.getenv("LAB_ORIGIN", "http://127.0.0.1:18765")
A, B = "speech_latent_watermark", "speech_privacy_porcupine"
BITS = "1100010000100110"


def require(ok, why):
    if not ok:
        raise RuntimeError(why)


def http(path, body=None, headers=None, status=200):
    c = HTTPConnection("127.0.0.1", 18765, timeout=180)
    try:
        h = {"Host": urlsplit(ORIGIN).netloc, **(headers or {})}
        c.request("GET" if body is None else "POST", path, body=body, headers=h)
        r = c.getresponse()
        data = r.read()
        require(r.status == status, f"HTTP {r.status}，预期 {status}")
        if path.startswith("/api/course/") and status in (200, 206):
            require("no-store" in r.getheader("Cache-Control", ""), "结果缺少缓存限制")
        return data
    finally:
        c.close()


def run(method, params, wav):
    boundary = secrets.token_hex(20)
    chunks = []
    for name, value in (("method_id", method), ("parameters", json.dumps(params))):
        chunks.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode())
    chunks.append((f'--{boundary}\r\nContent-Disposition: form-data; name="input_file"; filename="sample.wav"\r\n'
                   'Content-Type: audio/wav\r\n\r\n').encode())
    data = b"".join(chunks) + wav + f"\r\n--{boundary}--\r\n".encode()
    headers = {"Origin": ORIGIN, "Content-Type": "multipart/form-data; boundary=" + boundary}
    result = json.loads(http("/api/course/process", data, headers))
    files = {}
    for item in result["artifacts"]:
        name, url = item["filename"], item["url"]
        require(re.fullmatch(r"/api/course/results/[\w-]+/" + re.escape(name), url), "结果路径不符")
        raw = http(url)
        if name.endswith(".wav"):
            require(raw[:4] == b"RIFF" and raw[8:12] == b"WAVE", "音频无效")
            require(http(url, headers={"Range": "bytes=0-43"}, status=206) == raw[:44], "试听分段不符")
            files[name] = raw
        else:
            files[name] = json.loads(raw)
    return files


def check():
    require(json.loads(http("/healthz"))["ready"], "服务未就绪")
    page = http("/").decode()
    assets = re.findall(r'"\./(assets/[^"]+)"', page)
    require("算法研究平台" in page and len(assets) >= 2 and all(http("/"+a) for a in assets),
            "课程首页资源不完整")
    methods = json.loads(http("/methods/index.json"))
    require(len(methods) == 4 and all(mid+".json" in methods for mid in (A, B)), "方法索引不符")
    for filename in methods:
        m = json.loads(http("/methods/"+filename))
        if m["id"] in (A, B):
            require(m["adapter"]["endpoint"] == ORIGIN + "/api/course/process", "接口与网页地址不同")
        for example in m.get("examples", []):
            for what in ("input", "output"):
                require(http("/"+example[what]["src"]), "样例素材缺失")
    for path in ("/weights/model.pt", "/app.py", "/api/info", "/web/index.html", "/assets.json"):
        http(path, status=404)
    http("/", headers={"Host": "invalid.example"}, status=400)
    http("/api/course/process", b"", {"Origin": "https://invalid.example"}, 403)
    print("课程首页、四份配置、样例、来源限制与文件隔离通过", flush=True)
    wav = http(f"/samples/{A}/input.wav")
    embedded = run(A, {"mode": "embed", "bits": BITS, "attack": "ec6"}, wav)
    report = embedded["latent.json"]
    require("marked.wav" in embedded and report["matched_bits"] == 16 and report["decoded_bits"] == BITS,
            "6 kbps 重编码检测与样例预期不一致")
    blind = run(A, {"mode": "detect", "attack": "clean"}, embedded["ec6.wav"])["latent.json"]
    require(blind["original_bits"] is None and blind["decoded_bits"] == BITS, "盲检不符")
    private = run(B, {"depth": "5"}, http(f"/samples/{B}/input.wav"))
    code = private["code.json"]
    require(code["index"] == 10 and code["code"] == private["porcupine.json"]["code"] == "01010", "量化不符")
    print(json.dumps(dict(device=report["device"], matched_bits=report["matched_bits"],
                          ec6_score=round(report["score"], 6), blind=blind["decoded_bits"],
                          blind_score=round(blind["score"], 6), code=code["code"]), ensure_ascii=False))


if __name__ == "__main__":
    check()
