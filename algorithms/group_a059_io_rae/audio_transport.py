"""Local mono WAV transformations for paired transport experiments."""

from io import BytesIO

import av
import numpy as np

from audio_privacy import Audio, decode_wav, encode_wav
from check_transcode import mp3_round_trip


def _mono(wav):
    audio = decode_wav(wav)
    if audio.channels != 1:
        raise ValueError("This transport benchmark expects mono PCM")
    return audio


def _decoded_wav(encoded, rate):
    resampler = av.AudioResampler(format="s16", layout="mono", rate=rate)
    chunks = []
    with av.open(encoded) as source:
        for frame in source.decode(audio=0):
            chunks.extend(part.to_ndarray().astype("<i2", copy=False).tobytes() for part in resampler.resample(frame))
        chunks.extend(part.to_ndarray().astype("<i2", copy=False).tobytes() for part in resampler.resample(None))
    pcm = b"".join(chunks)
    if not pcm:
        raise ValueError("Transport produced no decoded PCM samples")
    return encode_wav(Audio(rate, 1, len(pcm) // 2, pcm), pcm)


def _codec_round_trip(wav, container, codec, bit_rate=None, encoding_rate=None):
    audio = _mono(wav)
    encoded = BytesIO()
    with av.open(BytesIO(wav)) as original, av.open(encoded, mode="w", format=container) as sink:
        stream = sink.add_stream(codec, rate=encoding_rate or audio.rate)
        stream.layout = "mono"
        if bit_rate is not None:
            stream.bit_rate = bit_rate
        for frame in original.decode(audio=0):
            for packet in stream.encode(frame):
                sink.mux(packet)
        for packet in stream.encode(None):
            sink.mux(packet)
    encoded.seek(0)
    return _decoded_wav(encoded, audio.rate)


def opus_round_trip(wav):
    return _codec_round_trip(wav, "ogg", "libopus", bit_rate=16000, encoding_rate=48000)


def flac_round_trip(wav):
    return _codec_round_trip(wav, "flac", "flac")


def pcm_rewrap(wav):
    audio = _mono(wav)
    return encode_wav(audio, audio.pcm)


def resample_via_8khz(wav):
    audio = _mono(wav)
    low_rate = _decoded_wav(BytesIO(wav), 8000)
    return _decoded_wav(BytesIO(low_rate), audio.rate)


def halve_amplitude(wav):
    audio = _mono(wav)
    pcm = np.rint(np.frombuffer(audio.pcm, dtype="<i2").astype(np.float64) / 2).astype("<i2")
    return encode_wav(audio, pcm.tobytes())


TRANSPORTS = {"original": lambda wav: wav, "pcm_rewrap": pcm_rewrap, "flac": flac_round_trip,
              "opus_16kbit": opus_round_trip, "mp3_64kbit": mp3_round_trip,
              "resample_8khz": resample_via_8khz, "half_amplitude": halve_amplitude}
