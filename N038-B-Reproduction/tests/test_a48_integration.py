from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from n038b.a48 import A48Adapter, load_interface, synthetic_reference_input
from n038b.a48_torch import A48Torch

ROOT = Path(__file__).resolve().parents[1]
A48_PRESENT = (ROOT / "external").is_dir() and any((ROOT / "external").glob("a48_*/models.json"))
pytestmark = pytest.mark.skipif(
    not A48_PRESENT,
    reason="A-owned A48 handoff is not included; see external/README.md",
)


@pytest.fixture(scope="module")
def example():
    adapter = A48Adapter(121)
    wave, bits = synthetic_reference_input()
    marked, public = adapter.embed(wave, bits)
    return adapter, bits, marked, public, adapter.make_blocks(marked, public)


def test_frozen_receiver_public_metadata_and_payload_response(example):
    adapter, bits, marked, public, blocks = example
    assert blocks.shape == (32, 1, 128, 128)
    assert blocks.dtype == np.float32
    assert not {"labels", "payload", "original_audio", "basis"}.intersection(public)
    probabilities = adapter.predict(marked, public)
    np.testing.assert_array_equal(probabilities >= .5, bits)
    # A new payload must alter waveform-derived predictions; constant output
    # and label-in-metadata implementations would fail this check.
    rng = np.random.default_rng(998)
    t = np.arange(len(marked)) / 16000
    unrelated = (.2 * np.sin(2 * np.pi * 617 * t) + rng.normal(0, .02, len(t))).astype(np.float32)
    marked_new, public_new = adapter.embed(unrelated, 1-bits)
    predicted_new = adapter.predict(marked_new, public_new) >= .5
    assert np.mean(predicted_new != bits) > .9
    with pytest.raises(ValueError):
        adapter.make_blocks(marked, {**public, "labels": bits.tolist()})
    with pytest.raises(ValueError):
        adapter.make_blocks(marked[:-1], public)


@pytest.mark.parametrize("seed", [121, 129])
def test_torch_port_matches_reference_and_differentiates(example, seed):
    torch.set_num_threads(2)
    adapter = A48Adapter(seed)
    blocks = example[-1][:2].copy()
    # Test generic inputs too, to exercise the exact convolution path rather
    # than rely on the special constant-center magnification in pack().
    rng = np.random.default_rng(38)
    inputs = [blocks, rng.normal(0, .2, (2, 1, 128, 128)).astype("f")]
    model = A48Torch(adapter.weights)
    for array in inputs:
        expected = adapter.api.predict(array, adapter.weights)
        full = adapter.network.predict(array.transpose(0, 2, 3, 1), adapter.weights)
        np.testing.assert_allclose(full, expected, rtol=2e-5, atol=2e-6)
        actual = torch.sigmoid(model(torch.from_numpy(array)))
        np.testing.assert_allclose(actual.detach().numpy(), expected, rtol=2e-5, atol=2e-6)
    target = torch.randint(0, 2, actual.shape).float()
    (actual - target).square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert all(p.grad.abs().sum() > 0 for p in model.parameters())
