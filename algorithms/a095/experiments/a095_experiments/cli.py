"""Command line entry point: python -m a095_experiments.cli <command>."""
from __future__ import annotations

import argparse
from pathlib import Path

from .audit import audit_baseline
from .methods import load_methods
from .paths import DATA_DIR, RESULTS_DIR
from .prepare_data import prepare
from .report import generate_report
from .runner import compute_metrics, run_experiments


def _cmd_prepare(args: argparse.Namespace) -> None:
    prepare(data_dir=args.data_dir, force=args.force, protocol=args.protocol)


def _cmd_run(args: argparse.Namespace) -> Path:
    return run_experiments(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        method_ids=args.methods,
        methods_config_path=args.methods_config,
        device=args.device,
        steps=args.steps,
        seed=args.seed,
        limit=args.limit,
        per_gender=args.per_gender,
        threads=args.threads,
        workers=args.workers,
        timeout=args.timeout,
        run_id=args.run_id,
        resume=not args.no_resume,
        skip_metrics=args.skip_metrics,
    )


def _cmd_metrics(args: argparse.Namespace) -> None:
    compute_metrics(args.run_dir, whisper_device=args.whisper_device)


def _cmd_report(args: argparse.Namespace) -> None:
    path = generate_report(args.run_dir)
    print(f"report: {path}")


def _cmd_clip_study(args: argparse.Namespace) -> Path:
    from .amplitude import run_clip_study
    return run_clip_study(
        run_dir=args.run_dir,
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        method_ids=args.methods,
        per_gender=args.per_gender,
        samples=args.samples,
        controls=args.controls,
        device=args.device,
        threads=args.threads,
        workers=args.workers,
        timeout=args.timeout,
        force=args.force,
        skip_metrics=args.skip_metrics,
    )


def _cmd_analyze(args: argparse.Namespace) -> None:
    from .analysis import analyze_run
    path = analyze_run(args.run_dir, clip_dir=args.clip_dir, out_dir=args.out_dir)
    print(f"analysis: {path}")


def _cmd_all(args: argparse.Namespace) -> None:
    prepare(data_dir=args.data_dir, force=False, protocol=args.protocol)
    run_dir = run_experiments(
        data_dir=args.data_dir, out_dir=args.out_dir, method_ids=args.methods,
        methods_config_path=args.methods_config,
        device=args.device, steps=args.steps, seed=args.seed, limit=args.limit,
        per_gender=args.per_gender, threads=args.threads, workers=args.workers,
        timeout=args.timeout, run_id=args.run_id, resume=not args.no_resume,
        skip_metrics=args.skip_metrics,
    )
    if not args.skip_metrics:
        _cmd_report(argparse.Namespace(run_dir=run_dir))


def _add_run_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--methods", default=None, help="逗号分隔，例如 seedvc,global,token,smooth21")
    parser.add_argument("--methods-config", type=Path, default=None,
                        help="方法配置 JSON；正式实验用 configs/methods_formal.json")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None, help="按 manifest 顺序取前 N 条")
    parser.add_argument("--per-gender", type=int, default=None, help="每个性别取前 N 条（小规模验证）")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--timeout", type=int, default=2400)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--skip-metrics", action="store_true")
    parser.add_argument("--protocol", default="pilot", choices=["pilot", "formal30"])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="A095 basic experiments")
    sub = parser.add_subparsers(dest="command", required=True)

    prepare_parser = sub.add_parser("prepare-data", help="从 LibriSpeech parquet 生成 10 条评测数据与 AR 参考")
    prepare_parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    prepare_parser.add_argument("--protocol", default="pilot", choices=["pilot", "formal30"])
    prepare_parser.add_argument("--force", action="store_true")
    prepare_parser.set_defaults(func=_cmd_prepare)

    run_parser = sub.add_parser("run", help="批量运行选定方法与样本（含指标）")
    _add_run_args(run_parser)
    run_parser.set_defaults(func=lambda args: print(f"run dir: {_cmd_run(args)}"))

    metrics_parser = sub.add_parser("metrics", help="对已有 run 重新计算指标")
    metrics_parser.add_argument("--run-dir", type=Path, required=True)
    metrics_parser.add_argument("--whisper-device", default=None, choices=["cpu", "cuda"])
    metrics_parser.set_defaults(func=_cmd_metrics)

    report_parser = sub.add_parser("report", help="生成 CSV/图表/Markdown 报告")
    report_parser.add_argument("--run-dir", type=Path, required=True)
    report_parser.set_defaults(func=_cmd_report)

    clip_parser = sub.add_parser(
        "clip-study",
        help="削波受控诊断：关闭声码器 clamp 重生成子集，并比较自适应幅值控制",
    )
    clip_parser.add_argument("--run-dir", type=Path, required=True,
                             help="已完成指标计算的正式 run 目录")
    clip_parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    clip_parser.add_argument("--out-dir", type=Path, default=None,
                             help="默认 <run-dir>/clip_study")
    clip_parser.add_argument("--methods", default="global,smooth21")
    clip_parser.add_argument("--per-gender", type=int, default=3)
    clip_parser.add_argument("--samples", default=None, help="逗号分隔的样本 id，覆盖 per-gender")
    clip_parser.add_argument("--controls", default=None,
                             help="逗号分隔；默认 raw,clamp_full,peak_norm,limiter,"
                                  "loudness_match,loudness_peak,loudness_limiter")
    clip_parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    clip_parser.add_argument("--threads", type=int, default=2)
    clip_parser.add_argument("--workers", type=int, default=2)
    clip_parser.add_argument("--timeout", type=int, default=2400)
    clip_parser.add_argument("--force", action="store_true", help="重跑已有未截断 raw")
    clip_parser.add_argument("--skip-metrics", action="store_true")
    clip_parser.set_defaults(func=lambda args: print(f"clip study dir: {_cmd_clip_study(args)}"))

    analyze_parser = sub.add_parser(
        "analyze",
        help="最终科学性检查：完整性、配对统计、CAM++/ECAPA 一致性、消融与削波分析",
    )
    analyze_parser.add_argument("--run-dir", type=Path, required=True)
    analyze_parser.add_argument("--clip-dir", type=Path, default=None,
                                help="默认 <run-dir>/clip_study")
    analyze_parser.add_argument("--out-dir", type=Path, default=None,
                                help="默认 <run-dir>/analysis")
    analyze_parser.set_defaults(func=_cmd_analyze)

    all_parser = sub.add_parser("all", help="prepare-data + run + report")
    _add_run_args(all_parser)
    all_parser.set_defaults(func=_cmd_all)

    list_parser = sub.add_parser("list-methods", help="打印方法配置")
    list_parser.add_argument("--methods-config", type=Path, default=None)
    list_parser.set_defaults(func=_list_methods)

    audit_parser = sub.add_parser("audit-baseline", help="核查内置匿名基线的两阶段因果行为")
    audit_parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    audit_parser.add_argument("--out-dir", type=Path, default=None)
    audit_parser.add_argument("--steps", type=int, default=5)
    audit_parser.add_argument("--samples-per-gender", type=int, default=1)
    audit_parser.add_argument("--workers", type=int, default=3)
    audit_parser.add_argument("--seed", type=int, default=1234)
    audit_parser.add_argument("--timeout", type=int, default=2400)
    audit_parser.set_defaults(func=lambda args: print(
        "audit dir: " + str(audit_baseline(
            data_dir=args.data_dir, out_dir=args.out_dir, steps=args.steps,
            samples_per_gender=args.samples_per_gender, workers=args.workers,
            seed=args.seed, timeout=args.timeout,
        ))
    ))
    return parser


def _list_methods(args: argparse.Namespace | None = None) -> None:
    path = getattr(args, "methods_config", None) if args is not None else None
    _, methods = load_methods(path)
    for method in methods:
        print(f"{method.id:>18}  {method.label:<32} kind={method.kind:<5} "
              f"target={method.target:<6} ar={method.ar_target:<11} "
              f"convert_style={method.convert_style} "
              f"anon_only={method.anonymization_only} "
              f"stage2_zero={method.stage2_zero_condition} "
              f"projection={method.projection_mode} "
              f"cfg=({method.scale1},{method.scale2})")


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
