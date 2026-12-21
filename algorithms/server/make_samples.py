"""生成前端方法配置里要用的输入/输出样例。

《算法接入规范》要求每个方法至少一组真实样例：输入和输出都必须是本次算法实际跑出来的，
不能拿别的东西充数。所以这个脚本直接调服务层跑一遍，把原始音频和加水印后的音频
写进前端仓库的 public/samples/<方法ID>/。

用法：
    python server/make_samples.py --input data/test/<某条>.flac
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from a040_service import A040Service  # noqa: E402
from common import load_audio_any, save_wav  # noqa: E402

METHOD_ID = "a040_latentmark"


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="样例输入音频")
    ap.add_argument("--view", default="snac_24")
    ap.add_argument("--attack", default="none")
    ap.add_argument("--target_sdr", type=float, default=42.0)
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--frontend", default=str(root / "repos" / "algorithm_research_frontend"))
    args = ap.parse_args()

    src = Path(args.input)
    if not src.is_file():
        print(f"找不到输入文件：{src}", file=sys.stderr)
        return 2

    dest = Path(args.frontend) / "public" / "samples" / METHOD_ID
    dest.mkdir(parents=True, exist_ok=True)

    svc = A040Service()
    wav, sr = load_audio_any(src)
    wm = svc.get_model(args.view, "cluster", 1.5, 1.5, args.steps, args.target_sdr)

    marked, _ = wm.embed(wav, sr)
    marked_sr = int(wm.wm_sr)

    # 样例输入统一转成 WAV，前端直接能播
    save_wav(dest / "input.wav", wav, sr)
    save_wav(dest / "output.wav", marked, marked_sr)

    clean = wm.margins(wav, sr)
    marked_margins = wm.margins(marked, marked_sr)
    score_clean = float(sum(clean.values()) / len(clean))
    score_marked = float(sum(marked_margins.values()) / len(marked_margins))

    print(f"样例已写入 {dest}")
    print(f"  input.wav   {sr} Hz  {wav.shape[-1] / sr:.2f}s  score={score_clean:+.3f}")
    print(f"  output.wav  {marked_sr} Hz  {marked.shape[-1] / marked_sr:.2f}s  score={score_marked:+.3f}")
    print(f"  参数：view={args.view} attack={args.attack} target_sdr={args.target_sdr:g} steps={args.steps}")

    cfg_path = Path(args.frontend) / "public" / "methods" / f"{METHOD_ID}.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        for ex in cfg.get("examples", []):
            ex["parameters"] = {"mode": "embed", "codec_view": args.view, "attack": args.attack,
                                "target_sdr": int(args.target_sdr), "steps": args.steps}
        cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"  已同步样例参数到 {cfg_path.name}")

    if not (score_clean <= 0 < score_marked):
        print("警告：样例的检测分数不符合预期（干净音频应为负、加水印后应为正）", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
