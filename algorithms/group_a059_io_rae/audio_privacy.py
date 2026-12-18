"""Mute a selected PCM interval and seal a byte-exact recovery copy."""

from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
from hashlib import sha256
from io import BytesIO
import os
import re
import wave

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt


MAGIC = b"APW1"
MAX_WAV = 24 * 1024 * 1024
HEADER_SIZE = len(MAGIC) + 16 + 12
MAX_PACKAGE = MAX_WAV + HEADER_SIZE + 16


@dataclass(frozen=True)
class Audio:
    rate: int
    channels: int
    frames: int
    pcm: bytes

    @property
    def frame_size(self):
        return self.channels * 2


def read_limited(path, limit):
    with open(path, "rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError("文件超过大小上限（WAV 最大 24 MiB）。")
    return data


def decode_wav(data):
    try:
        with wave.open(BytesIO(data), "rb") as stream:
            if stream.getsampwidth() != 2 or stream.getnchannels() not in (1, 2):
                raise ValueError("请选择 16 位单声道或双声道 PCM WAV。")
            audio = Audio(stream.getframerate(), stream.getnchannels(),
                          stream.getnframes(), stream.readframes(stream.getnframes()))
    except (wave.Error, EOFError) as exc:
        raise ValueError("无法读取 PCM WAV。") from exc
    if audio.frames == 0 or len(audio.pcm) != audio.frames * audio.frame_size:
        raise ValueError("WAV 为空或音频数据不完整。")
    return audio


def encode_wav(audio, pcm):
    buffer = BytesIO()
    with wave.open(buffer, "wb") as stream:
        stream.setparams((audio.channels, 2, audio.rate, audio.frames, "NONE", "not compressed"))
        stream.writeframes(pcm)
    return buffer.getvalue()


def interval_frames(audio, start, end):
    if not all(re.fullmatch(r"[0-9]{1,6}(?:\.[0-9]{1,6})?", value) for value in (start, end)):
        raise ValueError("请输入非负的秒数，最多保留六位小数。")
    begin, finish = Decimal(start), Decimal(end)
    if not 0 <= begin < finish or finish * audio.rate > audio.frames:
        raise ValueError("请输入音频时长内的有效起止时间。")
    first = int((begin * audio.rate).to_integral_value(rounding=ROUND_FLOOR))
    last = int((finish * audio.rate).to_integral_value(rounding=ROUND_CEILING))
    return first, last


def derive_key(password, salt):
    if not 12 <= len(password) <= 128:
        raise ValueError("口令长度需为 12–128 个字符。")
    return Scrypt(salt=salt, length=32, n=2**15, r=8, p=1).derive(password.encode("utf-8"))


def protect(original, start, end, password):
    if len(original) > MAX_WAV:
        raise ValueError("WAV 最大支持 24 MiB。")
    audio = decode_wav(original)
    first, last = interval_frames(audio, start, end)
    start_byte, end_byte = first * audio.frame_size, last * audio.frame_size
    masked_pcm = audio.pcm[:start_byte] + bytes(end_byte - start_byte) + audio.pcm[end_byte:]
    public = encode_wav(audio, masked_pcm)
    salt, nonce = os.urandom(16), os.urandom(12)
    header = MAGIC + salt + nonce
    cipher = AESGCM(derive_key(password, salt))
    package = header + cipher.encrypt(nonce, original, header + sha256(public).digest())
    return public, package


def recover(public, package, password):
    if len(public) > MAX_WAV or not HEADER_SIZE + 16 <= len(package) <= MAX_PACKAGE:
        raise ValueError("音频或恢复包大小无效。")
    if not package.startswith(MAGIC):
        raise ValueError("无法识别恢复包格式。")
    header = package[:HEADER_SIZE]
    salt, nonce = header[len(MAGIC):len(MAGIC) + 16], header[-12:]
    cipher = AESGCM(derive_key(password, salt))
    try:
        original = cipher.decrypt(nonce, package[HEADER_SIZE:], header + sha256(public).digest())
    except InvalidTag as exc:
        raise ValueError("恢复失败。请核对口令，以及保护音频和恢复包是否来自同一次处理。") from exc
    decode_wav(original)
    return original
