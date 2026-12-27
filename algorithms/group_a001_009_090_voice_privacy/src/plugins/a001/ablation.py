"""Table 4 消融：只改"损失权重"6 行，其余代码逐字节保持上游原样。

为什么用文本替换而不是复制一份实现：复制会产生第二份"真相"，日后必然与上游漂移；
文本替换可以断言"每处替换恰好命中 1 次"，并把 unified diff 存进 run 目录供审计。
"""
from __future__ import annotations

import difflib
import os
import sys
import types

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# 上游 E2E_VGuard.py:503-507 的原文（wav2vec2 分支）
_ORIG = """            weight_asr = 1
            if self.asr_name.startswith("wav2vec2"):
                weight_feature = 500
                weight_psy = 5e-3
                weight_l2 = 0.1"""

VARIANTS = {
    "full": _ORIG,
    "no_fea": _ORIG.replace("weight_feature = 500", "weight_feature = 0"),
    "no_asr": _ORIG.replace("weight_asr = 1", "weight_asr = 0"),
    "no_psy_l2": _ORIG.replace("weight_psy = 5e-3", "weight_psy = 0.0").replace(
        "weight_l2 = 0.1", "weight_l2 = 0"),
}


def _patched_source(upstream_dir: str, variant: str) -> tuple[str, str]:
    path = os.path.join(upstream_dir, "E2E_VGuard.py")
    src = open(path, encoding="utf-8").read()
    if variant not in VARIANTS:
        raise KeyError(f"unknown variant {variant}; 可选 {list(VARIANTS)}")
    if src.count(_ORIG) != 1:
        raise RuntimeError(
            "上游权重块与预期不一致（可能上游已更新）；请在 ablation.py 里同步 _ORIG"
        )
    out = src.replace(_ORIG, VARIANTS[variant])
    diff = "".join(
        difflib.unified_diff(
            src.splitlines(keepends=True), out.splitlines(keepends=True),
            fromfile="E2E_VGuard.py:upstream", tofile=f"E2E_VGuard.py:{variant}",
        )
    )
    return out, diff


def build_class(upstream_dir: str, device: str, variant: str = "full"):
    from src.plugins.a001.compat import install

    install(upstream_dir, device)
    src, diff = _patched_source(upstream_dir, variant)
    name = f"E2E_VGuard_abl_{variant}"
    mod = types.ModuleType(name)
    mod.__file__ = os.path.join(upstream_dir, f"E2E_VGuard_{variant}.py")
    mod.__dict__["_ABLATION_DIFF"] = diff
    cwd = os.getcwd()
    try:
        os.chdir(upstream_dir)  # 上游用相对路径读 config
        exec(compile(src, mod.__file__, "exec"), mod.__dict__)  # noqa: S102
    finally:
        os.chdir(cwd)
    return mod.E2E_VGuard


def save_diff(run_dir: str, upstream_dir: str, variant: str) -> None:
    _, diff = _patched_source(upstream_dir, variant)
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, f"ablation_{variant}.diff"), "w", encoding="utf-8") as f:
        f.write(diff)


if __name__ == "__main__":
    for v in VARIANTS:
        _, d = _patched_source(sys.argv[1], v)
        print(f"===== {v} =====\n{d}")
