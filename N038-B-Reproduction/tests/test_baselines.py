import numpy as np

from n038b.attacks import additive_noise, gain, lowpass, requantize
from n038b.baselines import PhaseCodingWatermarker, QIMWatermarker, SSAWWatermarker
from n038b.bits import random_bits
from n038b.metrics import bit_error_rate, psnr_db, snr_db
from n038b.audio import pcm16_roundtrip, save_wav, load_wav


def synthetic_audio(sample_rate: int = 16000, seconds: float = 30.0) -> np.ndarray:
    t = np.arange(int(sample_rate * seconds), dtype=np.float32) / sample_rate
    carrier = 0.25 * np.sin(2 * np.pi * 440 * t) + 0.12 * np.sin(2 * np.pi * 997 * t)
    noise = np.random.default_rng(11).normal(0, 0.03, len(t))
    return (carrier + noise).astype(np.float32)


def test_clean_roundtrips():
    audio = synthetic_audio()
    bits = random_bits(32, 3801)
    for watermarker in (QIMWatermarker(), SSAWWatermarker(strength=0.04), PhaseCodingWatermarker()):
        marked, metadata = watermarker.embed(audio, bits)
        recovered = watermarker.extract(marked, metadata)
        assert bit_error_rate(bits, recovered) == 0.0
        assert np.isfinite(snr_db(audio, marked))
        assert np.isfinite(psnr_db(audio, marked))


def test_non_desynchronizing_attacks_preserve_shapes():
    audio = synthetic_audio(seconds=2.0)
    assert additive_noise(audio, 20, 1).shape == audio.shape
    assert gain(audio, -3).shape == audio.shape
    assert lowpass(audio, 16000, 5000).shape == audio.shape
    assert requantize(audio, 8).shape == audio.shape


def test_metadata_can_recreate_nondefault_decoder():
    audio = synthetic_audio()
    bits = random_bits(16, 41)
    for custom, decoder in [(QIMWatermarker(bin_index=64, delta_ratio=0.15), QIMWatermarker()),
                            (SSAWWatermarker(frame_length=1024, hop_length=1024, seed=41, strength=0.2), SSAWWatermarker())]:
        marked, metadata = custom.embed(audio, bits)
        assert bit_error_rate(bits, decoder.extract(marked, metadata.to_dict())) == 0


def test_in_memory_pcm_matches_actual_wav(tmp_path):
    source = np.array([-1., -.1, 0., .1, 1.], dtype=np.float32)
    path = tmp_path / "pcm.wav"
    save_wav(path, source)
    _, restored = load_wav(path)
    np.testing.assert_array_equal(restored, pcm16_roundtrip(source))


def test_qim_survives_pcm16_on_very_quiet_input():
    audio = synthetic_audio() * .001
    payload = random_bits(32, 38)
    method = QIMWatermarker()
    marked, metadata = method.embed(audio, payload)
    restored = pcm16_roundtrip(marked)
    assert bit_error_rate(payload, method.extract(restored, metadata)) == 0

