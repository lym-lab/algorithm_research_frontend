#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""云端开机后自检：一条命令确认公网服务已就绪，可以直接上台演示。

    python scripts/check_cloud.py                      # 默认查 1.94.232.200
    python scripts/check_cloud.py --host 1.94.232.200 --timeout 300

逐项检查（全部通过才打印 [READY]）：
    1. GET  /api/health        健康检查 status == ok
    2. GET  /openapi.json      核心接口齐全（10 个必须全在）+ 平台适配端点存在
    3. GET  /                 首页含 5 个页签与「一键演示」
    4. GET  /api/demo         一键演示：载荷还原 LEGIT-2026、BER 0.00%、PESQ 有值
    5. POST /api/embed/download -> POST /api/detect
                               盲提取闭环：载荷还原 LEGIT-2026 且判决 = 检测到水印
    6. POST /api/simulate      攻击表 25 行（14 常用 + 10 失同步 + 1 真实场景）
    7. POST /api/platform/process
                               平台接入契约：multipart 上传 -> artifacts -> 产物可下载
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
import urllib.error
import urllib.request

# Windows 控制台默认 GBK，打印 emoji（如 ⚡）会抛 UnicodeEncodeError，
# 表现为「6/6 全过之后仍然 traceback 退出码非 0」。这里统一改成 UTF-8。
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

DEFAULT_HOST = "1.94.232.200"

#: 合并版必须提供的核心接口；缺任何一个都说明云端跑的是旧代码
REQUIRED_PATHS = [
    "/",
    "/api/health",
    "/api/config",
    "/api/demo",
    "/api/sample.wav",
    "/api/embed",
    "/api/embed/download",
    "/api/detect",
    "/api/attack",
    "/api/simulate",
]

#: 算法研究平台接入所需的适配端点（2026-12-25 起）
PLATFORM_PATHS = [
    "/api/platform/process",
    "/api/platform/manifest",
    "/api/platform/files/{name}",
]


class Checker:
    def __init__(self, base: str, timeout: int):
        self.base = base.rstrip("/")
        self.timeout = timeout
        self.items: list[tuple[str, bool, str]] = []

    def _req(self, path, method="GET", data=None, headers=None):
        req = urllib.request.Request(
            self.base + path, data=data, method=method, headers=headers or {}
        )
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return resp.status, resp.read(), time.time() - t0

    def record(self, name: str, ok: bool, detail: str = ""):
        self.items.append((name, bool(ok), detail))
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  — {detail}" if detail else ""))
        return ok

    # ------------------------------------------------------------------ #
    def check_health(self):
        try:
            st, body, dt = self._req("/api/health")
            d = json.loads(body)
            ok = st == 200 and d.get("status") == "ok"
            return self.record(
                "1) 健康检查 /api/health", ok,
                f"{dt:.2f}s  fs={d.get('fs')}  capacity={d.get('payload_capacity_bps')} bps",
            )
        except Exception as exc:
            return self.record("1) 健康检查 /api/health", False, f"{type(exc).__name__}: {exc}")

    def check_paths(self):
        try:
            st, body, _ = self._req("/openapi.json")
            paths = sorted(json.loads(body).get("paths", {}).keys())
            missing = [p for p in REQUIRED_PATHS if p not in paths]
            plat_missing = [p for p in PLATFORM_PATHS if p not in paths]
            ok = not missing
            note = f"{len(paths)} 个"
            if missing:
                note += f"（缺少核心接口 {missing}，说明云端跑的是旧版）"
            if plat_missing:
                note += f"；缺平台适配端点 {plat_missing}"
            else:
                note += "；平台适配端点齐全"
            return self.record("2) 接口数 /openapi.json", ok, note)
        except Exception as exc:
            return self.record("2) 接口数 /openapi.json", False, f"{type(exc).__name__}: {exc}")

    def check_platform(self):
        """平台接入端点：multipart 契约与产物下载。"""
        try:
            st, wav, _ = self._req("/api/sample.wav")
            body, hdr = _multipart(
                {
                    "method_id": "ssvr_tfjf_speech_watermark",
                    "parameters": json.dumps({"payload": "LEGIT-2026", "blind_detect": True}),
                },
                {"audio": ("sample.wav", wav, "audio/wav")},
            )
            st, b, _ = self._req("/api/platform/process", "POST", body, hdr)
            doc = json.loads(b)
            artifacts = doc.get("artifacts", [])
            ok = st == 200 and len(artifacts) >= 1
            detail = f"{len(artifacts)} 个产物"
            if ok:
                url = artifacts[0].get("url", "")
                st2, blob, _ = self._req(url.replace(self.base, ""))
                ok = st2 == 200 and len(blob) > 0
                detail += f"，产物下载 {st2} / {len(blob)} B"
            return self.record("7) 平台接入端点 /api/platform/process", ok, detail)
        except Exception as exc:
            return self.record(
                "7) 平台接入端点 /api/platform/process", False, f"{type(exc).__name__}: {exc}"
            )

    def check_index(self):
        try:
            st, body, _ = self._req("/")
            html = body.decode("utf-8", "ignore")
            tabs = ["水印嵌入", "水印检测", "攻击仿真", "方法与参数", "一键演示"]
            missing = [t for t in tabs if t not in html]
            ok = st == 200 and not missing
            return self.record(
                "3) 首页 5 个页签", ok,
                "全部存在" if ok else f"缺: {missing}",
            )
        except Exception as exc:
            return self.record("3) 首页 5 个页签", False, f"{type(exc).__name__}: {exc}")

    def check_demo(self):
        try:
            st, body, dt = self._req("/api/demo")
            d = json.loads(body)
            m = d.get("metrics", {})
            pesq = m.get("pesq")
            ok = (
                st == 200
                and d.get("decoded_text") == "LEGIT-2026"
                and float(m.get("ber_percent", 100)) < 0.5
                and len(d.get("rows", [])) >= 10
                and pesq is not None
            )
            detail = (
                f"{dt:.2f}s  SNR={m.get('snr_db')} dB  PESQ={pesq if pesq is not None else 'None(本机无 pesq)'}"
                f"  BER={m.get('ber_percent')}%  {m.get('n_bits')}bit/{m.get('n_frames')}帧  {len(d.get('rows', []))}行攻击"
            )
            return self.record("4) 一键演示 /api/demo", ok, detail)
        except Exception as exc:
            return self.record("4) 一键演示 /api/demo", False, f"{type(exc).__name__}: {exc}")

    def check_blind_roundtrip(self):
        try:
            st, wav, _ = self._req("/api/sample.wav")
            body, hdr = _multipart(
                {"j": "8", "d": "0.3", "adaptive": "true", "payload": "LEGIT-2026", "seed": "20260315"},
                {"file": ("sample.wav", wav, "audio/wav")},
            )
            st, wm, _ = self._req("/api/embed/download", "POST", body, hdr)
            body2, hdr2 = _multipart({"j": "8", "n_bits": "500"}, {"file": ("watermarked.wav", wm, "audio/wav")})
            st2, det, _ = self._req("/api/detect", "POST", body2, hdr2)
            d = json.loads(det)
            ev = d.get("evidence", {})
            ok = (
                d.get("decoded_text") == "LEGIT-2026"
                and bool(d.get("detected"))
                and float(ev.get("ssvr_dev_ratio", 0)) > float(ev.get("threshold", 0.5))
            )
            return self.record(
                "5) 盲提取闭环 嵌入→下载→检测", ok,
                f"载荷={d.get('decoded_text')!r}  判决={'检测到水印' if d.get('detected') else '未检测到'}"
                f"  偏离占比={ev.get('ssvr_dev_ratio')}  (阈值 {ev.get('threshold')})",
            )
        except Exception as exc:
            return self.record("5) 盲提取闭环 嵌入→下载→检测", False, f"{type(exc).__name__}: {exc}")

    def check_simulate(self):
        try:
            st, wav, _ = self._req("/api/sample.wav")
            body, hdr = _multipart({"j": "8", "d": "0.3", "adaptive": "true"}, {"file": ("sample.wav", wav, "audio/wav")})
            st, b, dt = self._req("/api/simulate", "POST", body, hdr)
            rows = json.loads(b).get("rows", [])
            ok = st == 200 and len(rows) == 25
            return self.record(
                "6) 攻击仿真 /api/simulate", ok,
                f"{len(rows)} 行" + ("" if ok else "（应为 25：14 常用 + 10 失同步 + 1 真实场景）"),
            )
        except Exception as exc:
            return self.record("6) 攻击仿真 /api/simulate", False, f"{type(exc).__name__}: {exc}")

    def run(self) -> int:
        print(f"[check] 目标 {self.base}\n")
        for fn in (
            self.check_health,
            self.check_paths,
            self.check_index,
            self.check_demo,
            self.check_blind_roundtrip,
            self.check_simulate,
            self.check_platform,
        ):
            fn()
            print()
        passed = sum(1 for _, ok, _ in self.items if ok)
        total = len(self.items)
        if passed == total:
            print(f"[READY] {passed}/{total} 项全部通过 —— 公网服务已就绪，可以直接上台演示。")
            print(f"        浏览器打开 {self.base}/  （页签 ① 嵌入 → ② 检测 → ③ 攻击仿真 → ④ 方法与参数 → ⚡ 一键演示）")
            return 0
        print("[NOT READY] 只通过 {passed}/{total} 项。".format(passed=passed, total=total))
        print("        若第 2 项缺核心接口 → 云端跑的是旧版代码，重跑 deploy/deploy_to_ecs.py 同步。")
        print("        若第 7 项失败 → 平台适配端点不可用，检查 app/platform_api.py 是否已部署。")
        print("        若只有第 1 项失败 → 服务没起来，等 1 分钟后重试，或 systemctl restart wm-watermark。")
        return 1


def _multipart(fields, files):
    boundary = "----SSVRCheckBoundary"
    out = io.BytesIO()
    for k, v in fields.items():
        out.write(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode())
    for k, (fn, content, ctype) in files.items():
        out.write(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"; filename=\"{fn}\"\r\n"
            f"Content-Type: {ctype}\r\n\r\n".encode()
        )
        out.write(content)
        out.write(b"\r\n")
    out.write(f"--{boundary}--\r\n".encode())
    return out.getvalue(), {"Content-Type": f"multipart/form-data; boundary={boundary}"}


def main() -> int:
    ap = argparse.ArgumentParser(description="云端开机后自检")
    ap.add_argument("--host", default=DEFAULT_HOST)
    ap.add_argument("--port", type=int, default=80)
    ap.add_argument("--scheme", default="http")
    ap.add_argument("--timeout", type=int, default=300)
    args = ap.parse_args()
    base = f"{args.scheme}://{args.host}" + ("" if args.port == 80 else f":{args.port}")
    try:
        return Checker(base, args.timeout).run()
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
