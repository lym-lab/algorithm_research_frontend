"""Run repeatable CPU verification against the included synthetic speech."""

from hashlib import sha256
import json
from pathlib import Path
import platform
from statistics import median
from time import perf_counter

from audio_privacy import Audio, decode_wav, encode_wav, interval_frames, protect, recover


DEMO = Path(__file__).resolve().parent / "demo"
PASSWORD = "course-fixture-only-2026"


def expect_rejection(public, package, password):
    try:
        recover(public, package, password)
    except ValueError:
        return True
    raise AssertionError("Unexpected acceptance of modified input or incorrect password")


def last_byte_changed(data):
    return data[:-1] + bytes([data[-1] ^ 1])


def run():
    original = (DEMO / "sample.wav").read_bytes()
    times = json.loads((DEMO / "sample.json").read_text(encoding="utf-8"))
    audio = decode_wav(original)
    first, last = interval_frames(audio, times["start"], times["end"])
    begin, finish = first * audio.frame_size, last * audio.frame_size
    protection_ms, recovery_ms = [], []
    for _ in range(5):
        start = perf_counter()
        public, package = protect(original, times["start"], times["end"], PASSWORD)
        protection_ms.append((perf_counter() - start) * 1000)
        start = perf_counter()
        restored = recover(public, package, PASSWORD)
        recovery_ms.append((perf_counter() - start) * 1000)
        assert restored == original
    protected_audio = decode_wav(public)
    assert protected_audio.frames == audio.frames
    assert protected_audio.rate == audio.rate
    assert protected_audio.channels == audio.channels
    assert any(audio.pcm[begin:finish])
    assert protected_audio.pcm[begin:finish] == bytes(finish - begin)
    assert protected_audio.pcm[:begin] == audio.pcm[:begin]
    assert protected_audio.pcm[finish:] == audio.pcm[finish:]
    wrong_password = expect_rejection(public, package, "wrong-password-for-test")
    changed_package = expect_rejection(public, last_byte_changed(package), PASSWORD)
    changed_public = expect_rejection(last_byte_changed(public), package, PASSWORD)

    stereo = Audio(8000, 2, 32, b"\x01\x02\x03\x04" * 32)
    stereo_wav = encode_wav(stereo, stereo.pcm)
    stereo_public, stereo_package = protect(stereo_wav, "0.001", "0.003", PASSWORD)
    assert decode_wav(stereo_public).pcm == stereo.pcm[:32] + bytes(64) + stereo.pcm[96:]
    assert recover(stereo_public, stereo_package, PASSWORD) == stereo_wav
    try:
        protect(original, "0", "999", PASSWORD)
    except ValueError:
        pass
    else:
        raise AssertionError("Out-of-range interval accepted")

    return {
        "fixture": "English synthetic speech (Windows SAPI, Microsoft Zira)",
        "environment": {"os": platform.system(), "python": platform.python_version(), "cpu": platform.processor()},
        "rate_hz": audio.rate, "duration_seconds": round(audio.frames / audio.rate, 3),
        "masked_interval_seconds": times, "masked_frames": last - first,
        "masked_samples_all_zero": True, "samples_outside_mask_identical": True,
        "restored_file_byte_identical": True, "original_sha256": sha256(original).hexdigest(),
        "recovered_sha256": sha256(restored).hexdigest(),
        "wrong_password_rejected": wrong_password, "package_tampering_rejected": changed_package,
        "public_audio_tampering_rejected": changed_public, "stereo_passed": True,
        "out_of_range_interval_rejected": True,
        "wav_bytes": len(original), "recovery_package_bytes": len(package),
        "cpu_repetitions": len(protection_ms),
        "protect_median_ms": round(median(protection_ms), 1),
        "recover_median_ms": round(median(recovery_ms), 1),
    }


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
