from __future__ import annotations

import torch

from n019.wer_eval_vpc import trusted_checkpoint_loading


def test_trusted_checkpoint_loading_sets_and_restores_default(monkeypatch):
    calls = []

    def fake_load(*args, **kwargs):
        calls.append((args, kwargs))
        return "loaded"

    monkeypatch.setattr(torch, "load", fake_load)
    with trusted_checkpoint_loading():
        assert torch.load("checkpoint.pt") == "loaded"
        assert torch.load(
            "explicit.pt",
            weights_only=True,
        ) == "loaded"

    assert calls == [
        (("checkpoint.pt",), {"weights_only": False}),
        (("explicit.pt",), {"weights_only": True}),
    ]
    assert torch.load is fake_load
