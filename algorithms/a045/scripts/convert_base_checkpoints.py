"""One-off converter: Meta base checkpoints -> restricted-loader compatible.

Why this exists
---------------
`audioseal.load_generator('audioseal_wm_16bits')` resolves the model card's
`checkpoint:` URL through `torch.hub.load_state_dict_from_url`, whose
`weights_only` default is **False**, so every normal run of the upstream code
executes an unrestricted pickle. Measured structure of both official files
(top level `{'model', 'xp.cfg'}`) is a plain dict whose `xp.cfg['seanet']` is a
nested `omegaconf.DictConfig`, and that container is what the restricted
unpickler rejects: the allowlist probe reaches `omegaconf.base.ContainerMetadata`
and then fails with "Can only SETITEM for dict, OrderedDict, Counter, but got
collections.defaultdict". No `add_safe_globals` fixes that, so the official
`.pth` cannot be loaded with `weights_only=True` as-is.

What this does
--------------
Loads each SHA-256-verified official file exactly once, in this short-lived
process, and re-saves it as tensors + plain Python containers only. All later
loads (G3 checks, the G4 pipeline, the backend) go through
`AudioSeal.load_generator(<converted path>)`, whose local-file branch calls
`torch.load` with the post-2.6 default `weights_only=True`.

Safety statement: hash verification proves provenance, not semantic safety. The
unrestricted execution surface is reduced from "every run" to "this reviewed
conversion of two files fetched from Meta's official repository and verified
against their published LFS OIDs".
"""
import argparse
import collections
import hashlib
import json
from pathlib import Path

EXPECTED = {
    "generator_base.pth": "7a845b5fbe9364a63a3909d8ab3fe064d13a76ae4c2e983573e08c69b7b51748",
    "detector_base.pth": "8a78e8a83584113523e161fc599fcab10fd0e94c04d2eb9d2fa1e9ec91ab69d9",
}


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def to_plain(obj, lossy, path="xp.cfg"):
    """Recursively reduce to types the restricted unpickler accepts.

    Interpolations are *not* resolved: upstream ``parse_config`` rebuilds an
    OmegaConf tree from this dict and resolves it there, so ``${channels}``
    must survive verbatim for the converted file to behave identically.
    """
    import torch
    from omegaconf import OmegaConf

    if isinstance(obj, torch.Tensor):
        return obj
    if OmegaConf.is_config(obj):
        obj = OmegaConf.to_container(obj, resolve=False)
    if isinstance(obj, dict):
        return {k: to_plain(v, lossy, f"{path}/{k}") for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_plain(v, lossy, f"{path}[{i}]") for i, v in enumerate(obj)]
    if isinstance(obj, collections.abc.Set):
        return sorted(to_plain(v, lossy, path) for v in obj)
    if obj is None or isinstance(obj, (bool, int, float, str, bytes)):
        return obj
    lossy.append({"path": path, "type": type(obj).__name__, "repr": str(obj)[:120]})
    return str(obj)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, default=Path("weights/hf_facebook_audioseal"))
    ap.add_argument("--output", type=Path, default=Path("weights/converted"))
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    import torch

    report = {}
    for name, expected in EXPECTED.items():
        src = args.source / name
        got = sha256(src)
        if got != expected:
            raise SystemExit(f"refusing to convert {name}: sha256 {got} != published {expected}")

        checkpoint = torch.load(src, map_location="cpu", weights_only=False)
        keys = sorted(checkpoint)
        lossy = []
        cfg = checkpoint.get("xp.cfg")
        out = {}
        plain = to_plain(cfg, lossy) if cfg is not None else None
        if plain is not None:
            out["xp.cfg"] = plain
        model = checkpoint.get("model", checkpoint)
        tensors = {k: v for k, v in model.items() if isinstance(v, torch.Tensor)}
        if len(tensors) != len(model):
            raise SystemExit(f"{name}: model dict holds non-tensor entries {sorted(set(model) - set(tensors))}")
        out["model"] = tensors

        dst = args.output / (name.replace(".pth", "") + ".restricted.pt")
        torch.save(out, dst)

        # Prove the artifact is readable under the default restricted settings.
        reloaded = torch.load(dst, map_location="cpu")
        assert isinstance(reloaded, dict)
        same = all(torch.equal(tensors[k], reloaded["model"][k]) for k in tensors)
        encoded = json.dumps(plain, default=repr)
        report[name] = {
            "sha256_verified": True,
            "original_top_level_keys": keys,
            "n_state_dict_tensors": len(tensors),
            "config_keys_after_flattening": sorted(plain) if plain else None,
            "interpolations_preserved": "${" in encoded,
            "lossy_conversions": lossy,
            "converted_file": str(dst),
            "converted_bytes": dst.stat().st_size,
            "reload_with_weights_only_default": "ok",
            "tensors_bitwise_equal_after_roundtrip": bool(same),
        }
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
