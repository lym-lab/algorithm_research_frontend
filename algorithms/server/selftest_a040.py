"""A040 冒烟测试：不经过 HTTP，直接把 校准 → 嵌入 → 检测 → 攻击复检 跑一遍。

用途：环境刚装好时先确认算法链路是通的，再去接前端。
用法：
    python server/selftest_a040.py --audio_dir <音频目录> [--n_calib 8] [--view snac_24]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from a040_service import A040Service, available_attacks, available_views, lm  # noqa: E402
from common import new_run_dir  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio_dir", required=True)
    ap.add_argument("--n_calib", type=int, default=8, help="冒烟测试用少量文件，只为验证链路")
    ap.add_argument("--view", default="snac_24")
    ap.add_argument("--attack", default="gaussian")
    args = ap.parse_args()

    print("可用视图：", available_views())
    print("可用攻击：", available_attacks())
    if args.view not in available_views():
        print(f"视图 {args.view} 不可用", file=sys.stderr)
        return 2

    files = lm.list_audio_files(args.audio_dir, recursive=True)
    if len(files) < args.n_calib + 1:
        print(f"音频不够：需要至少 {args.n_calib + 1} 条，实际 {len(files)} 条", file=sys.stderr)
        return 2
    calib_files, test_file = files[: args.n_calib], files[args.n_calib]

    svc = A040Service()
    print(f"device = {svc.device}")

    t = time.time()
    payload = svc.save_calibration(args.view, "cluster", 1.5, calib_files, seconds=5.0)
    c = payload["calib"][args.view]
    print(f"[校准] {len(calib_files)} 条, {time.time() - t:.1f}s | "
          f"mu={c.mu:.4f} sigma={c.sigma:.4f} tau={c.tau:.4f} alpha={c.alpha:.4f}")

    run_dir = new_run_dir()
    t = time.time()
    result = svc.process(
        audio_path=Path(test_file),
        original_name=Path(test_file).name,
        params={"mode": "embed", "codec_view": args.view, "attack": args.attack,
                "target_sdr": 42, "steps": 150},
        run_dir=run_dir,
    )
    print(f"[处理] {time.time() - t:.1f}s -> {result['message']}")
    for a in result["artifacts"]:
        print(f"    {a['kind']:<6} {a['label']:<20} {a['url']}")

    import json
    report = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
    print(f"[分数] clean={report['clean']['score']:+.3f} "
          f"marked={report['marked']['score']:+.3f} "
          f"attacked={report.get('attacked', {}).get('score', float('nan')):+.3f}")
    print(f"[质量] SNR = {report['quality']['snr_db']}")

    ok = (not report["clean"]["detected"]) and report["marked"]["detected"]
    print("结论：", "链路正常（干净音频未误判、加水印后检出）" if ok else "链路异常，请检查上面分数")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
