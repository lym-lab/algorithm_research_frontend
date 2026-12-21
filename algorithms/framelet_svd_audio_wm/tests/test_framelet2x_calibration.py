"""References: Selesnick's Framelet2X ToolBoxDoc, filters1, afb and sfb.

The reference below evaluates the published extension, convolution and crop
formulas independently. It is not output from MATLAB or Octave.
https://eeweb.engineering.nyu.edu/iselesni/Framelet2X/ToolBoxDoc.pdf
"""

import numpy as np
import pytest

from src.framelet_svd_audio_wm.framelet import (
    FrameletLevelDetail,
    framelet_decompose,
    framelet_parseval_ratio,
    framelet_reconstruct,
    framelet_reconstruction_relative_error,
    get_selesnick_abdelnour_filters,
)
from src.framelet_svd_audio_wm.embed import embed_audio
from src.framelet_svd_audio_wm.extract import extract_watermark


REFERENCE_FILTERS = (
    np.array([0.00069616789827, -0.02692519074183, -0.04145457368920,
              0.19056483888763, 0.58422553883167, 0.58422553883167,
              0.19056483888763, -0.04145457368920, -0.02692519074183,
              0.00069616789827]),
    np.array([-0.00014203017443, 0.00549320005590, 0.01098019299363,
              -0.13644909765612, -0.21696226276259, 0.33707999754362,
              0.33707999754362, -0.21696226276259, -0.13644909765612,
              0.01098019299363, 0.00549320005590, -0.00014203017443]),
    np.array([0.00014203017443, -0.00549320005590, -0.00927404236573,
              0.07046152309968, 0.13542356651691, -0.64578354990472,
              0.64578354990472, -0.13542356651691, -0.07046152309968,
              0.00927404236573, 0.00549320005590, -0.00014203017443]),
)


def _reference_analysis(x):
    n = len(x)
    bands = []
    for channel, h in enumerate(REFERENCE_FILTERS):
        half = len(h) // 2
        extended = np.concatenate((x[:half][::-1], x, x[-half:][::-1]))
        convolution = np.convolve(extended, h)
        starts = (2 * half, 2 * half - 1, 2 * half + 1)
        counts = (n // 2, n // 2 + 1, n // 2 - 1)
        bands.append(convolution[starts[channel]:starts[channel] + 2 * counts[channel]:2].copy())
    bands[1][[0, -1]] /= np.sqrt(2)
    return bands


def _reference_synthesis(bands):
    low, band, high = (a.copy() for a in bands)
    n = 2 * len(low)
    band[[0, -1]] *= np.sqrt(2)
    high = np.concatenate(([0.0], high, [0.0]))
    outputs = []
    for channel, (coeff, h) in enumerate(zip((low, band, high), REFERENCE_FILTERS)):
        half = len(h) // 2
        if channel == 0:
            left = coeff[:half][::-1]
            right = coeff[-half - 1:][::-1]
            start = 3 * half - 1
        else:
            sign = -1 if channel == 2 else 1
            left = sign * coeff[1:half][::-1]
            right = sign * coeff[-half - 2:-1][::-1]
            start = 3 * half - 2
        extended = np.concatenate((left, coeff, right))
        upsampled = np.zeros(2 * len(extended))
        upsampled[::2] = extended
        outputs.append(np.convolve(upsampled, h[::-1])[start:start + n])
    return sum(outputs)


def test_published_filters():
    for actual, expected in zip(get_selesnick_abdelnour_filters(), REFERENCE_FILTERS):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("length", [128, 512])
@pytest.mark.parametrize("level", [1, 2, 3])
def test_multilevel_against_published_formulas(length, level):
    x = np.random.default_rng(2026 + length).normal(size=length)
    low, details = framelet_decompose(x, level)
    reference = x
    for j, detail in enumerate(details, 1):
        reference, expected_band, expected_high = _reference_analysis(reference)
        half = length // 2**j
        assert (len(reference), len(detail.highpass_1), len(detail.highpass_2)) == (half, half + 1, half - 1)
        np.testing.assert_allclose(detail.highpass_1, expected_band, rtol=0, atol=1e-10)
        np.testing.assert_allclose(detail.highpass_2, expected_high, rtol=0, atol=1e-10)
        actual_low, _ = framelet_decompose(x, j)
        np.testing.assert_allclose(actual_low, reference, rtol=0, atol=1e-10)
    np.testing.assert_allclose(low, reference, rtol=0, atol=1e-10)
    reconstructed = framelet_reconstruct(low, details)
    assert framelet_reconstruction_relative_error(x, reconstructed) < 1e-12
    assert abs(framelet_parseval_ratio(x, low, details) - 1) < 1e-12


@pytest.mark.parametrize(
    ("position", "supports"),
    [
        (0, ([0, 1, 2], [0, 1, 2, 3], [0, 1, 2])),
        (64, ([30, 31, 32, 33, 34], [30, 31, 32, 33, 34, 35], [29, 30, 31, 32, 33, 34])),
        (127, ([61, 62, 63], [61, 62, 63, 64], [60, 61, 62])),
    ],
)
def test_impulse_phase_and_boundary(position, supports):
    x = np.zeros(128)
    x[position] = 1
    low, details = framelet_decompose(x, 1)
    bands = (low, details[0].highpass_1, details[0].highpass_2)
    for actual, expected, support in zip(bands, _reference_analysis(x), supports):
        np.testing.assert_array_equal(np.flatnonzero(np.abs(actual) > 1e-14), support)
        np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=0)


def test_synthesis_matches_published_formula_for_arbitrary_subbands():
    rng = np.random.default_rng(42)
    for n in (16, 128, 512):
        bands = (rng.normal(size=n // 2), rng.normal(size=n // 2 + 1), rng.normal(size=n // 2 - 1))
        actual = framelet_reconstruct(bands[0], [FrameletLevelDetail(*bands[1:])])
        np.testing.assert_allclose(actual, _reference_synthesis(bands), atol=1e-10, rtol=0)
        x = rng.normal(size=n)
        low, details = framelet_decompose(x, 1)
        analysis_dot = sum(np.dot(a, b) for a, b in zip(
            (low, details[0].highpass_1, details[0].highpass_2), bands
        ))
        np.testing.assert_allclose(np.dot(x, actual), analysis_dot, atol=1e-12, rtol=0)


def test_rejects_malformed_subbands_and_short_stage():
    with pytest.raises(ValueError, match="bandpass and highpass lengths"):
        framelet_reconstruct(np.zeros(16), [FrameletLevelDetail(np.zeros(16), np.zeros(16))])
    with pytest.raises(ValueError, match="shorter than half"):
        framelet_decompose(np.zeros(8), 2)


def test_unidentified_legacy_metadata_warns(tmp_path):
    path = tmp_path / "metadata.npz"
    x = np.random.default_rng(42).normal(size=128)
    bits = np.array([0, 1] * 6, dtype=np.uint8)
    marked = embed_audio(x, bits, alpha=0.05, metadata_path=path, frame_length=128)
    with np.load(path, allow_pickle=False) as archive:
        metadata = {key: archive[key] for key in archive.files if key != "framelet_transform"}
    np.savez_compressed(path, **metadata)
    with pytest.warns(RuntimeWarning, match="unidentified Framelet"):
        extract_watermark(marked, metadata_path=path, epsilon=0.025)
