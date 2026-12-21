"""Artifacts for the synchronous course robustness demo."""

import numpy as np

from watermark.baseline import SAMPLE_RATE, _read_wav
from .attacks import PAPER, EXTRA, apply, plan
from .run import decode_metrics

HTTP_ATTACKS = PAPER + EXTRA


def analyze(pipeline, source, marked, folder, params, options):
    attack_name = params.get("attack", "gaussian20")
    if attack_name not in HTTP_ATTACKS:
        raise ValueError("请选择受支持的失真条件。")
    seed = params.get("attack_seed", 46)
    if type(seed) is not int or not 0 <= seed <= 2**63 - 1:
        raise ValueError("失真随机种子须为非负整数。")
    bits = params.get("watermark", "10100101")
    attack = plan(attack_name, seed)
    observed_path, actual = apply(attack, marked, folder / "distorted.wav")
    try:
        report = pipeline.extract(observed_path, len(bits), **options)
    except ValueError as exc:
        stats = {"status": "extract_failed", "complete_recovery": 0, "error": str(exc)}
    else:
        stats = decode_metrics(report, bits, len(bits), False, detector=True)
    attack_meta = {**attack.metadata(), **actual}
    original_wave, marked_wave = _read_wav(source), _read_wav(marked)
    input_power = float(np.sum(original_wave ** 2))
    distortion = float(np.sum((original_wave - marked_wave) ** 2))
    stats.update(
        snr_db=float(10 * np.log10(max(input_power, 1e-18) / max(distortion, 1e-18))),
        requested_bps=len(bits) * SAMPLE_RATE / len(marked_wave),
        recovered_bps=len(bits) * SAMPLE_RATE / len(marked_wave) if stats["complete_recovery"] else 0,
    )
    return {"metrics": stats, "attack": attack_meta, "expected_bits": bits}, observed_path
