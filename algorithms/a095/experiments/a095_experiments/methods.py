"""Method registry: official A095 presets plus the Seed-VC baseline."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .paths import EXPERIMENTS_DIR

METHODS_CONFIG = EXPERIMENTS_DIR / "configs" / "methods.json"


@dataclass(frozen=True)
class Method:
    id: str
    label: str
    kind: str
    description: str = ""
    target: str = "source"
    ar_target: str = "ar_ref"
    convert_style: bool = True
    anonymization_only: bool = False
    stage2_zero_condition: bool | None = None
    vocoder_clamp: bool = True
    projection_mode: str = "smooth"
    smooth_kernel: int = 21
    scale1: float = 1.1
    scale2: float = 2.8
    extra: dict[str, Any] = field(default_factory=dict)


def load_methods(path: Path | None = None) -> tuple[dict[str, Any], list[Method]]:
    config = json.loads((path or METHODS_CONFIG).read_text())
    defaults = config["defaults"]
    methods = []
    for raw in config["methods"]:
        merged = dict(defaults)
        merged.update({k: v for k, v in raw.items() if k != "extra"})
        smooth_kernel = merged.pop("smooth_kernel", 21)
        extra = {k: merged.pop(k) for k in ("length_adjust", "top_p", "temperature",
                                            "repetition_penalty")
                 if k in merged}
        extra.update(raw.get("extra", {}))
        methods.append(
            Method(
                id=merged["id"],
                label=merged["label"],
                kind=merged["kind"],
                description=merged.get("description", ""),
                target=merged.get("target", "source"),
                ar_target=merged.get("ar_target", "ar_ref"),
                convert_style=merged.get("convert_style", True),
                anonymization_only=bool(merged.get("anonymization_only", False)),
                stage2_zero_condition=merged.get("stage2_zero_condition"),
                vocoder_clamp=bool(merged.get("vocoder_clamp", True)),
                projection_mode=merged.get("projection_mode", "smooth"),
                smooth_kernel=int(merged.get("smooth_kernel", smooth_kernel)),
                scale1=float(merged.get("scale1", 1.1)),
                scale2=float(merged.get("scale2", 2.8)),
                extra=extra,
            )
        )
    ids = [m.id for m in methods]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate method ids: {ids}")
    return config, methods


def select_methods(methods: list[Method], ids: str | None) -> list[Method]:
    if not ids:
        return methods
    wanted = [x.strip() for x in ids.split(",") if x.strip()]
    by_id = {m.id: m for m in methods}
    missing = [x for x in wanted if x not in by_id]
    if missing:
        raise ValueError(f"unknown methods: {missing}; valid: {sorted(by_id)}")
    return [by_id[x] for x in wanted]
