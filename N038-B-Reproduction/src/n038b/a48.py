"""Verified access to the frozen A handoff without editing its source files.

A's modules use global imports (core/network/n038). Call this loader once in a
dedicated process; conflicting existing modules are rejected, never replaced.
"""
from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path
import sys

import numpy as np


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def verify_handoff() -> tuple[Path, dict]:
    root = project_root()
    receipt = json.loads((root / "results/a48_import_receipt.json").read_text(encoding="utf-8"))
    handoff = (root / receipt["directory"]).resolve()
    if not handoff.is_relative_to(root / "external"):
        raise ValueError("Handoff path must stay under external/")
    for relative, expected in receipt["files"].items():
        path = (handoff / relative).resolve()
        if not path.is_relative_to(handoff) or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Handoff file changed: {relative}")
    return handoff, receipt


def load_interface():
    handoff, receipt = verify_handoff()
    for name in ("core", "network", "curve", "n038", "a_cpu", "frozen_interface"):
        existing = sys.modules.get(name)
        if existing is not None:
            origin = getattr(existing, "__file__", None)
            if origin is None or not Path(origin).resolve().is_relative_to(handoff):
                raise RuntimeError(f"Module {name} already belongs to another project; use a fresh process")
    sys.path.insert(0, str(handoff))
    try:
        interface = importlib.import_module("frozen_interface")
        network = importlib.import_module("network")
    finally:
        sys.path.remove(str(handoff))
    return interface, network, handoff, receipt


class A48Adapter:
    def __init__(self, seed: int):
        self.api, self.network, self.handoff, self.receipt = load_interface()
        rows = json.loads((self.handoff / "models.json").read_text(encoding="utf-8"))
        self.row = next((row for row in rows if row["seed"] == seed), None)
        if self.row is None:
            raise ValueError(f"No frozen A48 seed {seed}")
        self.config = self.api.Config(tuple(self.row["position"]))
        self.weights = self.api.load_weights(self.handoff / self.row["weights"], self.row["weight_sha256"])

    def embed(self, audio, ciphertext_bits):
        return self.api.embed(audio, ciphertext_bits, self.config)

    def make_blocks(self, received_audio, public):
        # A's API already prohibits private host coefficients and label fields.
        return self.api.make_blocks(received_audio, public, self.config)

    def predict(self, received_audio, public):
        probabilities = self.api.predict(self.make_blocks(received_audio, public), self.weights)
        return probabilities[self.api.valid_mask(public)]


def synthetic_reference_input():
    """The diagnostic input shipped by A, never part of reproduction metrics."""
    rng = np.random.default_rng(18)
    t = np.arange(64000) / 16000
    audio = np.rint((np.sin(t * 880 * np.pi) * .30 + np.cos(t * 1060 * np.pi) * .2
                     + .015 * rng.normal(size=t.size)) * 32768).astype("<i2")
    return audio, rng.integers(0, 2, 1024, dtype="u1")


def synthetic_self_check() -> dict:
    root, receipt = verify_handoff()
    expected = json.loads((root / "reference.json").read_text(encoding="utf-8"))
    rows = json.loads((root / "models.json").read_text(encoding="utf-8"))
    results = []
    for row in rows:
        adapter = A48Adapter(row["seed"])
        wave, payload = synthetic_reference_input()
        marked, public = adapter.embed(wave, payload)
        blocks = adapter.make_blocks(marked, public)
        received = (adapter.api.predict(blocks, adapter.weights)[adapter.api.valid_mask(public)] >= .5).astype("u1")
        actual = {"seed": row["seed"], "errors": int((received != payload).sum()),
                  "marked_sha256": hashlib.sha256(marked.tobytes()).hexdigest(),
                  "output_sha256": hashlib.sha256(received.tobytes()).hexdigest()}
        reference = expected[str(row["seed"])]
        results.append({**actual, "block_shape": list(blocks.shape),
                        "error_count_match": actual["errors"] == reference["errors"],
                        "marked_hash_match": actual["marked_sha256"] == reference["marked_sha256"],
                        "output_hash_match": actual["output_sha256"] == reference["output_sha256"]})
    return {"scope": "synthetic_handoff_diagnostic_not_paper_result", "archive_sha256": receipt["archive_sha256"],
            "all_prediction_hashes_match": all(row["output_hash_match"] for row in results),
            "all_marked_hashes_match": all(row["marked_hash_match"] for row in results), "models": results}
