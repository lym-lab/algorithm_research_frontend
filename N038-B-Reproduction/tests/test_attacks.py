import numpy as np

from n038b.attacks import pcm16_quantize


def test_pcm16_quantize_is_clipped_grid_and_idempotent():
    values = np.array([-1.5, -1.0, -0.25, 0.0, 0.1, 0.99999, 1.2], dtype=np.float64)
    quantized = pcm16_quantize(values)
    assert quantized.shape == values.shape
    assert np.isfinite(quantized).all()
    assert quantized.min() >= -1.0
    assert quantized.max() < 1.0
    pcm = np.rint(quantized * 32768.0)
    assert np.array_equal(quantized, pcm / 32768.0)
    assert np.array_equal(pcm16_quantize(quantized), quantized)
    # A48's core.pcm floors; a fractional positive step must not round up.
    assert pcm16_quantize(np.array([0.75 / 32768.0]))[0] == 0.0
