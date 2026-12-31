import numpy as np

from n038b.bits import bits_to_bytes, bytes_to_bits, majority_decode, repeated_schedule
from n038b.metrics import classification_metrics, summarize
from n038b.metrics import log_spectral_distance


def test_bit_conversion_and_repetition():
    source = b"N038"
    bits = bytes_to_bits(source)
    assert bits_to_bytes(bits) == source
    repeated = repeated_schedule(np.array([0, 1, 1], dtype=np.uint8), 3)
    assert majority_decode(repeated, 3, 3).tolist() == [0, 1, 1]


def test_metrics_are_complete():
    truth = np.array([0, 0, 1, 1], dtype=np.uint8)
    predicted = np.array([0, 1, 1, 1], dtype=np.uint8)
    result = classification_metrics(truth, predicted)
    assert result["ber"] == 0.25
    assert {"accuracy", "precision", "recall", "f1", "mcc", "kappa"} <= result.keys()
    stats = summarize([1.0, 2.0, 3.0])
    assert stats["n"] == 3


def test_spectral_distance_identity_and_distortion():
    rng = np.random.default_rng(38)
    audio = rng.normal(0, .1, 4096)
    assert log_spectral_distance(audio, audio) == 0
    assert log_spectral_distance(audio, audio * .5) > 5

