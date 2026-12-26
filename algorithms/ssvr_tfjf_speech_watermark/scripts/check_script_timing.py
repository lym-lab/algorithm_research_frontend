# -*- coding: utf-8 -*-
"""统计《汇报逐字稿_PPT到演示.md》的真实口播时长。

规则（与人工掐表一致）：
- 只统计以 ">" 开头的引用块（= 真正念出来的台词）。
- 行内 "〔...〕" 是操作提示，要剥掉；但若剥完还有正文，正文仍然计入。
- 表格行、标题行、普通说明行都不念，不计。
- 语速默认 4.2 字/秒（约 250 字/分，常规汇报语速），可用 --rate 调整。

用法:
    python scripts/check_script_timing.py [--rate 4.2] [--md <路径>]
"""
import argparse
import io
import os
import re
import sys

DEFAULT_MD = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "docs",
    "汇报逐字稿_PPT到演示.md",
)
HINT_RE = re.compile(r"^〔[^〕]*〕\s*")
CLICK_RE = re.compile(r"点击约\s*(\d+)\s*秒")


def split_blocks(text):
    blocks, cur_h, cur = [], None, []
    for ln in text.split("\n"):
        if ln.startswith("## ") or ln.startswith("# "):
            if cur_h is not None:
                blocks.append((cur_h, "\n".join(cur)))
            cur_h, cur = ln.lstrip("# ").strip(), []
        else:
            cur.append(ln)
    if cur_h is not None:
        blocks.append((cur_h, "\n".join(cur)))
    return blocks


def spoken_of(body):
    out = []
    for ln in body.split("\n"):
        t = ln.strip()
        if not t or t.startswith("|"):
            continue
        if not t.startswith(">"):
            continue
        t = t.lstrip(">").strip()
        if t.startswith("⚠"):
            continue
        # 剥掉行首操作提示，但保留提示后的正文
        t = HINT_RE.sub("", t).strip()
        if t:
            out.append(t)
    return "\n".join(out)


def count_chars(text):
    """按“真正念出来的字符”计数：去掉加粗/反引号等 Markdown 标记与空白。"""
    t = re.sub(r"[*`]", "", text)
    return len(re.sub(r"\s", "", t))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", default=DEFAULT_MD)
    ap.add_argument("--rate", type=float, default=4.2)
    args = ap.parse_args()

    if not os.path.exists(args.md):
        print("[FAIL] 找不到逐字稿: %s" % args.md)
        return 1
    text = io.open(args.md, encoding="utf-8").read()

    ppt, demo, click = 0.0, 0.0, 0.0
    rows = []
    for h, body in split_blocks(text):
        if not (h.startswith("【") or h.startswith("演示")):
            continue
        n = count_chars(spoken_of(body))
        if n == 0:
            continue
        sec = n / args.rate
        if h.startswith("演示"):
            demo += sec
            m = CLICK_RE.search(h)
            if m:
                click += int(m.group(1))
            else:
                # 「演示 5 · 回 PPT（约 10 秒）」这类没有“点击约”的整段开销
                m2 = re.search(r"约\s*(\d+)\s*秒", h)
                if m2:
                    click += int(m2.group(1))
        else:
            ppt += sec
        rows.append((h, n, sec))

    w = max(len(r[0]) for r in rows) + 2
    print("%-*s%8s%8s" % (w, "段落", "字数", "秒数"))
    print("-" * (w + 18))
    for h, n, sec in rows:
        print("%-*s%8d%8.0f" % (w, h, n, sec))
    print("-" * (w + 18))
    wait = 5.0  # 一键演示 3s + 攻击仿真 2s：等后端算完
    total = ppt + demo + click + wait
    print("PPT 念白        %6.0f s  (%.1f 分)" % (ppt, ppt / 60))
    print("演示念白        %6.0f s" % demo)
    print("点击/翻页开销   %6.0f s" % click)
    print("等待后端结果    %6.0f s" % wait)
    print("总计            %6.0f s  = %.1f 分" % (total, total / 60))
    lo, hi = 8.6, 9.6
    print("目标 9.0 分     %s" % ("OK" if lo <= total / 60 <= hi else "需再调整"))
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
