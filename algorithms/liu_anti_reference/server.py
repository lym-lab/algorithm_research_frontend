"""平台接入用 HTTP 服务（FastAPI）。

按 docs/算法接入规范 实现：POST multipart/form-data，接收素材文件、
method_id 和 parameters（JSON 字符串），处理完成后返回 artifacts。

启动（在本目录下）：
  pip install fastapi uvicorn pillow python-multipart
  python server.py [--port 8300]

权重说明：ANE 模式需要 outputs/ane.pt，未提交到仓库，先运行
  python train_ane.py
训练得到（CPU 约 1 小时，300 步），或从小组 Release 下载后放入 outputs/。
PGD 模式不依赖训练权重，但单张约需 9 分钟（CPU）。
"""

import argparse
import io
import json
import time
import uuid
from pathlib import Path

import torch
import uvicorn
import yaml
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

BASE = Path(__file__).resolve().parent
FILES = BASE / "server_files"
FILES.mkdir(exist_ok=True)

app = FastAPI(title="Anti-Reference 主动防御")
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])
app.mount("/files", StaticFiles(directory=FILES), name="files")

CFG = yaml.safe_load(open(BASE / "configs" / "default.yaml", encoding="utf-8"))
IMG_SIZE = CFG["data"]["img_size"]

_state = {}


def get_target():
    if "target" not in _state:
        from pgd_attack import load_target
        _state["target"] = load_target(CFG)
    return _state["target"]


def get_ane():
    if "ane" not in _state:
        w = BASE / "outputs" / "ane.pt"
        if not w.exists():
            raise RuntimeError("缺少 outputs/ane.pt，请先运行 train_ane.py "
                               "训练 ANE 权重，或使用 mode=pgd。")
        from src.ane import AdversarialNoiseEncoder
        a = CFG["ane"]
        ane = AdversarialNoiseEncoder(IMG_SIZE, a["patch"], a["dim"],
                                      a["depth"], a["heads"],
                                      a["noise_scale"])
        ane.load_state_dict(torch.load(w, map_location="cpu",
                                       weights_only=False)["model"])
        ane.eval()
        _state["ane"] = ane
    return _state["ane"]


def protect(img, mode, strength, jpeg_test):
    """img: (1,3,H,W) in [0,1]。返回 (I_adv, 报告 dict)。"""
    t0 = time.time()
    if mode == "pgd":
        from src.attack import Attack
        from src.pgd import pgd_attack
        from src.proxies import build_default_modules
        if "pgd_attack_obj" not in _state:
            modules = build_default_modules(CFG["attack"]["token_dim"])
            _state["pgd_attack_obj"] = Attack(
                get_target(), modules, CFG["loss_pgd"], "cpu",
                augment=CFG["attack"]["augment"],
                t_range=tuple(CFG["attack"]["t_range"]))
        attack = _state["pgd_attack_obj"]
        pgd_cfg = CFG["pgd"]
        I_adv, _ = pgd_attack(
            img, lambda x: attack.loss_fn(x, img),
            eps_bound=strength, alpha=pgd_cfg["alpha"],
            iters=pgd_cfg["iters"], verbose_every=0)
    else:
        ane = get_ane()
        with torch.no_grad():
            noise = ane(img) * (strength / CFG["ane"]["noise_scale"])
            I_adv = (img + noise).clamp(0, 1)
    cost = time.time() - t0

    mse_n = ((img - I_adv) ** 2).mean().item()
    psnr = 10 * torch.log10(torch.tensor(1.0 / max(mse_n, 1e-12))).item()
    report = {
        "mode": mode,
        "protect_time_s": round(cost, 3),
        "psnr_db": round(psnr, 2),
        "noise_linf": round((I_adv - img).abs().max().item(), 4),
    }

    # 攻击效果：干净 vs 保护参考的一步重构特征距离（t=400）
    t = torch.tensor([CFG["eval"]["t_recon"]])
    with torch.no_grad():
        x0_clean, _ = get_target().reconstruct(img, t)
        x0_adv, _ = get_target().reconstruct(I_adv, t)
    cos = torch.nn.functional.cosine_similarity(
        x0_clean.flatten(1), x0_adv.flatten(1)).mean().item()
    report["recon_mse"] = round(((x0_clean - x0_adv) ** 2).mean().item(), 4)
    report["feat_dist"] = round(1 - cos, 4)

    if jpeg_test:
        from src.augment import diff_jpeg
        with torch.no_grad():
            x0_j, _ = get_target().reconstruct(diff_jpeg(I_adv, 70), t)
        cos2 = torch.nn.functional.cosine_similarity(
            x0_clean.flatten(1), x0_j.flatten(1)).mean().item()
        report["feat_dist_jpeg_q70"] = round(1 - cos2, 4)
    return I_adv, report


@app.post("/process")
async def process(input_file: UploadFile = File(...),
                  method_id: str = Form(""),
                  parameters: str = Form("{}")):
    try:
        params = json.loads(parameters or "{}")
    except json.JSONDecodeError:
        return JSONResponse({"error": "parameters 不是合法的 JSON 字符串"},
                            status_code=400)

    mode = params.get("mode", "ane")
    if mode not in ("ane", "pgd"):
        return JSONResponse({"error": "mode 只能是 ane 或 pgd"}, status_code=400)
    try:
        strength = float(params.get("strength", 0.05))
    except (TypeError, ValueError):
        return JSONResponse({"error": "strength 必须是数值"}, status_code=400)
    if not 0 < strength <= 0.1:
        return JSONResponse({"error": "strength 超出范围 (0, 0.1]"},
                            status_code=400)
    jpeg_test = bool(params.get("jpeg_test", False))

    raw = await input_file.read()
    try:
        pil = Image.open(io.BytesIO(raw)).convert("RGB").resize(
            (IMG_SIZE, IMG_SIZE))
    except Exception:
        return JSONResponse({"error": "文件无法解码为图像，请上传 PNG/JPEG"},
                            status_code=400)
    import numpy as np
    arr = np.asarray(pil, dtype=np.float32) / 255.0
    img = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)

    try:
        I_adv, report = protect(img, mode, strength, jpeg_test)
    except RuntimeError as e:
        return JSONResponse({"error": str(e)}, status_code=500)

    task = uuid.uuid4().hex[:12]
    out_dir = FILES / task
    out_dir.mkdir()
    out_img = out_dir / "protected.png"
    out_json = out_dir / "report.json"
    pil_out = Image.fromarray(
        (I_adv[0].permute(1, 2, 0).clamp(0, 1).numpy() * 255).astype("uint8"))
    pil_out.save(out_img)
    json.dump(report, open(out_json, "w"), ensure_ascii=False, indent=2)

    base = f"{app.state.public_url}/files/{task}"
    return {
        "message": f"防御处理完成（{mode} 模式，{report['protect_time_s']}s）",
        "artifacts": [
            {"kind": "image", "label": "保护后图像",
             "filename": "protected.png", "url": f"{base}/protected.png"},
            {"kind": "json", "label": "防御报告（耗时/PSNR/攻击效果）",
             "filename": "report.json", "url": f"{base}/report.json"},
        ],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1",
                   help="云端部署时用 0.0.0.0 对外开放")
    p.add_argument("--port", type=int, default=8300)
    p.add_argument("--public-url", default=None,
                   help="结果文件对外地址，如 http://1.2.3.4:8300；"
                        "默认 http://127.0.0.1:<port>")
    args = p.parse_args()
    app.state.port = args.port
    app.state.public_url = args.public_url or f"http://127.0.0.1:{args.port}"
    print(f"接口地址: http://{args.host}:{args.port}/process")
    print(f"结果地址前缀: {app.state.public_url}")
    print("结果文件在 server_files/ 下，重启服务后可手动清理。")
    uvicorn.run(app, host=args.host, port=args.port)
