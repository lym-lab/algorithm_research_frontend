"""Prove weights/converted/*.restricted.pt behaves exactly like the model card.

For generator and detector each:
  1. config parity - AudioSeal.parse_model yields the same resolved schema.
  2. weight parity - every state_dict tensor is bitwise equal.
  3. signal parity - one deterministic input gives bitwise equal watermark
                     residual, detector logits and detector message.
While loading the converted path, torch.load is guarded against
weights_only=False and torch.hub is blocked, so the check also proves that the
converted file is reached by the restricted local-file branch only.
"""
import contextlib
import hashlib
import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
CONVERTED = {
    "generator": ROOT / "weights/converted/generator_base.restricted.pt",
    "detector": ROOT / "weights/converted/detector_base.restricted.pt",
}
CARD = {"generator": "audioseal_wm_16bits", "detector": "audioseal_detector_16bits"}

SEED = 251102278
SR = 16000
N = SR * 6
NBITS = 16

REAL_LOAD = torch.load
REAL_HUB = torch.hub.load_state_dict_from_url
STRICT = False


def guarded_load(*args, **kwargs):
    if STRICT and kwargs.get("weights_only", None) is False:
        raise AssertionError(f"unrestricted torch.load on the converted path: {args[:1]}")
    return REAL_LOAD(*args, **kwargs)


def blocked_hub(*args, **kwargs):
    raise AssertionError("torch.hub was used to load a converted checkpoint")


@contextlib.contextmanager
def restrict(on):
    global STRICT
    previous = STRICT
    STRICT = on
    torch.load = guarded_load if on else REAL_LOAD
    torch.hub.load_state_dict_from_url = blocked_hub if on else REAL_HUB
    try:
        yield
    finally:
        STRICT = previous
        torch.load = REAL_LOAD
        torch.hub.load_state_dict_from_url = REAL_HUB


def config_type(kind):
    from audioseal.loader import AudioSealDetectorConfig, AudioSealWMConfig
    return AudioSealWMConfig if kind == "generator" else AudioSealDetectorConfig


def flatten(cfg):
    from omegaconf import OmegaConf
    return json.dumps(OmegaConf.to_container(cfg, resolve=True), sort_keys=True)


def compare_state_dicts(a, b):
    ka, kb = set(a.state_dict()), set(b.state_dict())
    mismatched = [k for k in ka & kb if not torch.equal(a.state_dict()[k], b.state_dict()[k])]
    return {
        "n_state_dict_tensors": len(ka),
        "keys_only_in_card": sorted(ka - kb),
        "keys_only_in_converted": sorted(kb - ka),
        "bitwise_mismatched_keys": mismatched,
    }


def compare_tensors(a, b):
    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        return {"bitwise_equal": bool(torch.equal(a, b)), "shape": list(a.shape),
                "max_abs_diff": float((a - b).abs().max())}
    if isinstance(a, tuple):
        return [compare_tensors(x, y) for x, y in zip(a, b)]
    raise TypeError(type(a))


def build(kind, source, strict, nbits=None):
    from audioseal import AudioSeal
    with restrict(strict):
        loader = AudioSeal.load_generator if kind == "generator" else AudioSeal.load_detector
        return loader(str(source), nbits=nbits).eval()


def parse(source, kind, strict, nbits=None):
    from audioseal.loader import AudioSeal as Loader
    with restrict(strict):
        return Loader.parse_model(str(source), config_type(kind), nbits=nbits)[1]


def signals(kind, model, carrier, message):
    with torch.inference_mode():
        if kind == "generator":
            return model.get_watermark(carrier, sample_rate=SR, message=message)
        return model(carrier, sample_rate=SR)


def main():
    torch.manual_seed(SEED)
    carrier = torch.randn(1, 1, N)
    message = torch.randint(0, 2, (1, 16)).float()

    report = {}
    for kind in ("generator", "detector"):
        cfg_card = parse(CARD[kind], kind, strict=False)
        cfg_conv = parse(CONVERTED[kind], kind, strict=True, nbits=NBITS)
        m_card = build(kind, CARD[kind], strict=False)
        m_conv = build(kind, CONVERTED[kind], strict=True, nbits=NBITS)

        s_card, s_conv = signals(kind, m_card, carrier, message), signals(kind, m_conv, carrier, message)
        compared = compare_tensors(s_card, s_conv)
        parity = {str(i): p for i, p in enumerate(compared)} if isinstance(compared, list) else compared
        sd = compare_state_dicts(m_card, m_conv)
        report[kind] = {
            "card_config_sha256_16": hashlib.sha256(flatten(cfg_card).encode()).hexdigest()[:16],
            "converted_config_sha256_16": hashlib.sha256(flatten(cfg_conv).encode()).hexdigest()[:16],
            "config_identical": flatten(cfg_card) == flatten(cfg_conv),
            "state_dict": sd,
            "signal_parity": parity,
        }

    ok = all(
        r["config_identical"]
        and not r["state_dict"]["keys_only_in_card"]
        and not r["state_dict"]["keys_only_in_converted"]
        and not r["state_dict"]["bitwise_mismatched_keys"]
        and _all_bitwise(r["signal_parity"])
        for r in report.values())
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not ok:
        raise SystemExit("equivalence FAILED")


def _all_bitwise(node):
    if isinstance(node, dict):
        if "bitwise_equal" in node:
            return bool(node["bitwise_equal"])
        return all(_all_bitwise(v) for v in node.values())
    return False


if __name__ == "__main__":
    main()
