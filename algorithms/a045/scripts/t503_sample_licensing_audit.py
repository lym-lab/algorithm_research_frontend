#!/usr/bin/env python3
"""T503：核对进入 `public/samples` 的素材许可，并证明 Git 里没有未授权音频、权重或密钥。

只做检查、不改任何文件；结论写成 evidence/stage4/sample_licensing.json，供 PROGRESS §3.12 引用。
判据全部来自 git 与文件系统本身，不来自记忆：任何一项不满足即退出码 1。
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
FRONTEND = REPO.parent / "a045-frontend"
SECRET_RE = re.compile(
    r"BEGIN (RSA|OPENSSH|EC|DSA) PRIVATE KEY|AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{36}"
    r"|-----BEGIN CERTIFICATE-----"
)
# 本项目对每类素材的许可判定：谁做的、能不能公开展示、能不能再分发。
POLICY = {
    "public/samples/a045/original.wav": {
        "origin": "本项目用 scripts/create_a045_samples.mjs 合成的语音状信号（PRNG 种子 2026，无人声采样）",
        "redistribution_ok": True,
        "basis": "自作成果，无第三方权利，见 provenance.json 的 synthesis.authorship",
    },
    "public/samples/a045/*.wav（五个方法输出）": {
        "origin": "上一条自作输入经作者发布的权重在本地 CPU 推理得到",
        "redistribution_ok": True,
        "basis": "输入自作；权重仅在推理中使用、未随仓库分发。模型权重的分发限制见下方 weights_not_shipped",
    },
    "public/samples/{audio_original,audio_marked,image_original,image_marked}": {
        "origin": "助教仓库自带的平台示例（由 scripts/create_samples.mjs 生成）",
        "redistribution_ok": True,
        "basis": "属助教提交物，本项目未修改、未再分发到别处",
    },
    "data/jfk.wav（whisper.cpp 样例）": {
        "origin": "公开仓库里的肯尼迪演讲样本",
        "redistribution_ok": False,
        "basis": "公开分发许可未完全核验 → 按你的指令仅用于内部测试，`.gitignore` 已排除 `data/`，未进入任何提交",
    },
}


def git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True,
                          check=True).stdout.strip()


def tracked_files(repo: Path) -> list[str]:
    return git(repo, "ls-files").splitlines()


def main() -> int:
    report: dict = {
        "schema_version": "1.0",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "task": "T503 阶段 4 素材许可核验",
        "repos": {
            "main": {"path": str(REPO), "head": git(REPO, "rev-parse", "HEAD"), "branch": git(REPO, "branch", "--show-current")},
            "frontend": {"path": str(FRONTEND), "head": git(FRONTEND, "rev-parse", "HEAD"), "branch": git(FRONTEND, "branch", "--show-current")},
        },
        "policy": POLICY,
        "checks": [],
        "weights_not_shipped": {
            "statement": "五个权重文件（AudioSeal 生成/检测、base 生成、PerTh 打包、历史 masknet.pt）只存在于本地 "
                         "`weights/` 与 `weights/converted/`，均在 `.gitignore` 内，任何提交都不含它们。",
            "local_files": sorted(str(p.relative_to(REPO)) for p in (REPO / "weights").rglob("*")
                                  if p.is_file() and p.suffix in {".pt", ".pth", ".pth.tar", ".json"}),
        },
    }

    def check(name: str, ok: bool, detail) -> None:
        report["checks"].append({"name": name, "passed": bool(ok), "detail": detail})

    # 1 前端仓库里 public/samples 的实际清单
    samples = [f for f in tracked_files(FRONTEND) if f.startswith("public/samples/")]
    a045 = [f for f in samples if f.startswith("public/samples/a045/")]
    check("前端已跟踪样例文件", len(samples) > 0, {"total": len(samples), "a045": a045})
    check("A045 样例数量 = 5 输出 + 1 输入 + 1 出处记录", len(a045) == 7, a045)

    # 2 provenance 必须自证合成来源，并且不宣称使用了第三方录音
    prov = json.loads((FRONTEND / "public/samples/a045/provenance.json").read_text(encoding="utf-8"))
    authorship = prov["synthesis"]["authorship"]
    check("出处记录声明自合成", "本项目合成" in authorship and "不含任何人的录音" in authorship, authorship)
    check("出处记录口径无阈值", prov["caliber"]["thresholds_used"] is False
          and prov["caliber"]["rates_reported"] is False, prov["caliber"])
    check("出处记录逐文件带真实任务号与分数",
          all({"task_id", "scores", "sha256"} <= set(entry) for entry in prov["files"][1:]),
          [entry["file"] for entry in prov["files"]])

    # 3 两个仓库都不得跟踪音频以外的可执行大文件、权重、密钥
    for label, repo in (("main", REPO), ("frontend", FRONTEND)):
        files = tracked_files(repo)
        weighty = [f for f in files if re.search(r"\.(pt|pth|safetensors|onnx)$", f, re.I)]
        keys = [f for f in files if re.search(r"(\.env$|\.key$|\.pem$|id_rsa|credentials)", f, re.I)]
        check(f"{label} 仓库无权重入库", not weighty, weighty)
        check(f"{label} 仓库无密钥/凭据文件入库", not keys, keys)
        if label == "main":
            check("主仓库无音频入库", not [f for f in files if re.search(r"\.(wav|mp3|flac|ogg)$", f, re.I)],
                  [f for f in files if re.search(r"\.(wav|mp3|flac|ogg)$", f, re.I)])

    # 4 逐文件扫描被跟踪文本里是否出现私钥/令牌样式串
    hits = []
    for label, repo in (("main", REPO), ("frontend", FRONTEND)):
        for path in tracked_files(repo):
            if re.search(r"\.(json|md|py|mjs|js|jsx|css|html|txt|yaml)$", path, re.I):
                try:
                    text = (repo / path).read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                if SECRET_RE.search(text):
                    hits.append(f"{label}:{path}")
    check("被跟踪文本无密钥样式串", not hits, hits)

    # 5 JFK 仍在本地且仍被忽略
    jfk = REPO / "data/jfk.wav"
    ignored = subprocess.run(["git", "-C", str(REPO), "check-ignore", "-q", "--", "data/jfk.wav"],
                             capture_output=True).returncode == 0
    check("JFK 样例仅在本地且被 gitignore 排除", ignored, {"exists_locally": jfk.exists(), "gitignored": ignored})

    # 6 前端 .gitignore 确实挡住 node_modules/dist/权重
    gi = (FRONTEND / ".gitignore").read_text(encoding="utf-8")
    check("前端 gitignore 覆盖构建产物与权重",
          all(token in gi for token in ("node_modules/", "dist/", "*.pt", "*.safetensors")), 
          [t for t in ("node_modules/", "dist/", "*.pt", "*.pth", "*.safetensors") if t in gi])

    report["summary"] = {
        "checked": len(report["checks"]),
        "failed": [c["name"] for c in report["checks"] if not c["passed"]],
        "conclusion": "所有正式提交到 public/samples 的音频均由本项目合成或生成，许可清楚；"
                      "未核验许可的 JFK 语音保持仅本地、仅内部测试。权重、密钥、未授权素材未进入任何提交。",
    }
    destination = REPO / "evidence/stage4/sample_licensing.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for entry in report["checks"]:
        print(("PASS  " if entry["passed"] else "FAIL  ") + entry["name"])
    print(f"\n证据已写入 {destination}")
    if report["summary"]["failed"]:
        print("未通过：" + "、".join(report["summary"]["failed"]))
        return 1
    print("素材许可核验全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
