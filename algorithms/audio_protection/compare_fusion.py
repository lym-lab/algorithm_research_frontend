"""对照首窗、三窗多数票、三窗平均 logit。仅复算交付的 CSV 时不需要第三方库。"""
from collections import defaultdict, Counter
from pathlib import Path
import argparse
import csv
import json
import os

RESULTS = Path(__file__).resolve().parent / "results"


def compare(path):
    groups = defaultdict(dict)
    with path.open(encoding="utf-8-sig", newline="") as source:
        for r in csv.DictReader(source):
            group = groups[r["condition"], r["utterance"]]
            if r["window"] in group:
                raise ValueError("重复记录 " + r["utterance"])
            group[r["window"]] = r
    totals = defaultdict(Counter)
    for (condition, uid), rows in groups.items():
        if set(rows) != {"w1", "w2", "w3", "pooled"}:
            raise ValueError("缺少完整窗口 " + uid)
        msg = rows["pooled"]["message"]
        if len(msg) != 16 or set(msg) - set("01") or any(
            r["message"] != msg or len(r["decoded"]) != 16 or set(r["decoded"]) - set("01")
            for r in rows.values()
        ):
            raise ValueError("消息或长度异常 " + uid)
        # 多数票和平均 logit 采用完全相同的检出门槛，分开比较位判决的差异。
        bits = [rows[w]["decoded"] for w in ("w1", "w2", "w3")]
        vote = "".join("1" if col.count("1") >= 2 else "0" for col in zip(*bits))
        detected = rows["pooled"]["tp"] == "1"
        first = rows["w1"]["tp"] == "1" and bits[0] == msg
        hard = detected and vote == msg
        soft = detected and rows["pooled"]["decoded"] == msg
        totals[condition].update(n=1, first=first, vote=hard, average=soft,
                                 improved=soft and not hard, lost=hard and not soft)
    return totals


def demo():
    from runtime import torch
    from watermark import RATE, load_model, sf
    device = torch.device(os.getenv("LAB_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu"))
    sound, sr = sf.read(RESULTS / "demo/ec6.wav", dtype="float32")
    if sr != RATE or sound.shape != (9 * RATE,):
        raise ValueError("演示音频应为 24 kHz 单声道 9 秒 WAV")
    metadata = json.loads((RESULTS / "demo/latent.json").read_text(encoding="utf-8-sig"))
    target = metadata["original_bits"]
    model = load_model(device)
    with torch.inference_mode():
        scores, logits = model.read(torch.from_numpy(sound)[None, None].to(device))
    print(f"重新读取 ec6.wav，设备 {device}，检出分数 {scores.mean().item():.6f}，阈值 {model.threshold:.6f}")
    print("只列出三个窗判决不全相同的位，位号从 1 开始。")
    for pos, values in enumerate(logits[0].T, 1):
        votes = int((values > 0).sum())
        if votes in (0, 3):
            continue
        avg = values.mean().item()
        seq = ", ".join(f"{x:.4f}" for x in values.tolist())
        print(f"第 {pos} 位，原值 {target[pos-1]}，logit [{seq}]，均值 {avg:.4f}，"
              f"多数票 {int(votes >= 2)}，按均值判决 {int(avg > 0)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=RESULTS / "watermark.csv")
    parser.add_argument("--demo", action="store_true", help="额外调用模型重新读取随包的 6 kbps 音频")
    args = parser.parse_args()
    print("各条件下检出且 16 位全对的条数。最后两列按多数票变为平均 logit 的方向统计。")
    keys = ("n", "first", "vote", "average", "improved", "lost")
    print("condition", *keys, sep="\t")
    for name, row in compare(args.csv).items():
        print(f"{name:<9}", *(row[k] for k in keys), sep="\t")
    if args.demo:
        demo()
