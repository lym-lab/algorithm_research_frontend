"""Store an authenticated recovery patch in an explicit RIFF/WAVE chunk."""

from hashlib import sha256
import os
from struct import Struct

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from audio_privacy import MAX_WAV, decode_wav, derive_key, interval_frames


CHUNK_ID = b"APC1"
CHUNK_HEADER = Struct("<4sI")
LENGTH = Struct("<I")
PATCH_HEADER = Struct("<III")
SALT_SIZE, NONCE_SIZE, TAG_SIZE = 16, 12, 16
WRAPPER_OVERHEAD = CHUNK_HEADER.size + PATCH_HEADER.size + SALT_SIZE + NONCE_SIZE + TAG_SIZE + 1
MAX_CARRIER = 2 * MAX_WAV + WRAPPER_OVERHEAD


def riff_chunks(wav):
    if len(wav) < 12 or wav[:4] != b"RIFF" or wav[8:12] != b"WAVE":
        raise ValueError("请选择标准 RIFF WAV 文件。")
    if LENGTH.unpack_from(wav, 4)[0] != len(wav) - 8:
        raise ValueError("WAV 的 RIFF 长度与文件不符。")
    offset = 12
    while offset < len(wav):
        if offset + CHUNK_HEADER.size > len(wav):
            raise ValueError("WAV 区块头不完整。")
        kind, size = CHUNK_HEADER.unpack_from(wav, offset)
        start = offset + CHUNK_HEADER.size
        end = start + size
        next_offset = end + (size & 1)
        if next_offset > len(wav):
            raise ValueError("WAV 区块数据不完整。")
        yield kind, offset, start, end, next_offset
        offset = next_offset


def as_riff(wave_and_chunks):
    return b"RIFF" + LENGTH.pack(len(wave_and_chunks)) + wave_and_chunks


def unique_chunk(wav, target):
    found = None
    for chunk in riff_chunks(wav):
        if chunk[0] == target:
            if found is not None:
                raise ValueError("WAV 含重复的数据区块或恢复区块。")
            found = chunk
    return found


def associated_data(public, header):
    return b"audio-privacy/RIFF/APC1\x00" + header + sha256(public).digest()


def create_carrier(original, public, start, end, password):
    if len(original) > MAX_WAV or len(public) > MAX_WAV:
        raise ValueError("输入 WAV 超出单文件封装上限。")
    if any(kind == CHUNK_ID for kind, *_ in riff_chunks(public)):
        raise ValueError("保护 WAV 已含恢复区块。")
    audio = decode_wav(original)
    first, last = interval_frames(audio, start, end)
    begin, finish = first * audio.frame_size, last * audio.frame_size
    data_chunk = unique_chunk(original, b"data")
    if data_chunk is None or data_chunk[3] - data_chunk[2] != len(audio.pcm):
        raise ValueError("单文件封装要求原始 WAV 含一个完整的 PCM 数据区块。")
    _, _, data_start, data_end, _ = data_chunk
    public_audio = decode_wav(public)
    expected = audio.pcm[:begin] + bytes(finish - begin) + audio.pcm[finish:]
    if (public_audio.rate, public_audio.channels, public_audio.pcm) != (audio.rate, audio.channels, expected):
        raise ValueError("保护 WAV 与原始音频及所选区间不匹配。")
    patch = (PATCH_HEADER.pack(data_start, begin, finish) + original[:data_start]
             + audio.pcm[begin:finish] + original[data_end:])
    salt, nonce = os.urandom(SALT_SIZE), os.urandom(NONCE_SIZE)
    header = salt + nonce
    cipher = AESGCM(derive_key(password, salt))
    payload = header + cipher.encrypt(nonce, patch, associated_data(public, header))
    padding = bytes(len(payload) & 1)
    return as_riff(public[8:] + CHUNK_HEADER.pack(CHUNK_ID, len(payload)) + payload + padding)


def recover_carrier(carrier, password, wav_limit=MAX_WAV):
    if len(carrier) > min(MAX_CARRIER, 2 * wav_limit + WRAPPER_OVERHEAD):
        raise ValueError("单文件载体超过大小上限。")
    chunk = unique_chunk(carrier, CHUNK_ID)
    if chunk is None:
        raise ValueError("此 WAV 不含恢复区块。若是普通保护 WAV，请另选配对恢复包。")
    _, offset, start, end, next_offset = chunk
    if next_offset != len(carrier):
        raise ValueError("恢复区块布局无效。")
    header_size = SALT_SIZE + NONCE_SIZE
    if offset > wav_limit or not header_size + TAG_SIZE <= end - start <= wav_limit + WRAPPER_OVERHEAD:
        raise ValueError("恢复区块大小无效。")
    if next_offset != end and carrier[end] != 0:
        raise ValueError("恢复区块的填充无效。")
    public = as_riff(carrier[8:offset])
    header = carrier[start:start + header_size]
    salt, nonce = header[:SALT_SIZE], header[SALT_SIZE:]
    cipher = AESGCM(derive_key(password, salt))
    try:
        patch = cipher.decrypt(nonce, carrier[start + header_size:end], associated_data(public, header))
    except InvalidTag as exc:
        raise ValueError("恢复认证失败。请核对口令，或重新获取完整的原始载体文件。") from exc
    if len(patch) < PATCH_HEADER.size:
        raise ValueError("恢复补丁不完整。")
    prefix_size, begin, finish = PATCH_HEADER.unpack_from(patch)
    audio = decode_wav(public)
    prefix_end = PATCH_HEADER.size + prefix_size
    segment_end = prefix_end + finish - begin
    if (prefix_size < 44 or not 0 <= begin < finish <= len(audio.pcm)
            or begin % audio.frame_size or finish % audio.frame_size or segment_end > len(patch)):
        raise ValueError("恢复补丁的采样位置无效。")
    pcm = audio.pcm[:begin] + patch[prefix_end:segment_end] + audio.pcm[finish:]
    original = patch[PATCH_HEADER.size:prefix_end] + pcm + patch[segment_end:]
    if len(original) > wav_limit or decode_wav(original).pcm != pcm:
        raise ValueError("恢复音频的格式或大小无效。")
    return original
