"""Experimental authenticated side-information watermark for MP3."""

import base64
from hashlib import sha256
import hmac
from io import BytesIO
from itertools import chain
import json
import os
import secrets

from mutagen.id3 import ID3, ID3NoHeaderError, PRIV

from .mp3 import MP3Error, SIGN_BITS_PER_FRAME, frames, stream_bounds


OWNER = 'n047.course.mp3/v1'
TAG_BITS = SIGN_BITS_PER_FRAME
MIN_COVERED_FRAMES = 4
MAX_SECONDS = 900


def configured_key():
    value = os.environ.get('N047_KEY', '')
    try:
        key = bytes.fromhex(value)
    except ValueError as error:
        raise ValueError('N047_KEY 应为 64 个十六进制字符') from error
    if len(key) != 32:
        raise ValueError('请用 N047_KEY 设置 32 字节项目验证密钥')
    return key


def bit_value(data, position):
    return (data[position // 8] >> (7 - position % 8)) & 1


def put_bit(data, position, bit):
    octet, shift = divmod(position, 8)
    mask = 128 >> shift
    data[octet] = (data[octet] & ~mask) | (mask if bit else 0)


def frame_tag(key, nonce, index, frame):
    main = bytearray(frame.main[:(frame.main_bits + 7) // 8])
    if frame.main_bits % 8:
        main[-1] &= 255 << (8 - frame.main_bits % 8)
    for position in frame.logical_carriers[:TAG_BITS]:
        put_bit(main, position, 0)
    message = b'N047 frame v1\0' + nonce + index.to_bytes(4, 'big')
    message += frame.main_bits.to_bytes(2, 'big') + frame.side + main
    return hmac.digest(key, message, 'sha256')[:TAG_BITS // 8]


def read_id3(data):
    try:
        return ID3(BytesIO(data))
    except ID3NoHeaderError:
        return ID3()


def as_mp3_frames(data):
    for index, frame in enumerate(frame for frame in frames(data) if not frame.info):
        if (index + 1) * 1152 > MAX_SECONDS * frame.rate:
            raise MP3Error('MP3 超过 15 分钟的处理上限')
        yield index, frame


def protect(data, key):
    """Embed frame tags into existing big-values sign bits and register coverage."""
    info = read_id3(data)
    if any(frame.owner == OWNER for frame in info.getall('PRIV')):
        raise MP3Error('输入已包含 N047 登记信息，请使用源 MP3 执行保护')
    nonce = secrets.token_bytes(16)
    result = bytearray(data)
    coverage = []
    changed = 0
    for index, frame in as_mp3_frames(data):
        eligible = len(frame.carriers) >= TAG_BITS
        coverage.append(eligible)
        if eligible:
            tag = frame_tag(key, nonce, index, frame)
            for position, site in enumerate(frame.carriers[:TAG_BITS]):
                value = bit_value(tag, position)
                changed += value != bit_value(data, site)
                put_bit(result, site, value)
    if sum(coverage) < MIN_COVERED_FRAMES:
        raise MP3Error('音频中有足够水印容量的帧太少')

    packed = bytearray((len(coverage) + 7) // 8)
    for position, eligible in enumerate(coverage):
        put_bit(packed, position, eligible)
    start, end = stream_bounds(result)
    registration = {
        'nonce': nonce.hex(),
        'frames': len(coverage),
        'coverage': base64.b64encode(packed).decode('ascii'),
        'audio_sha256': sha256(result[start:end]).hexdigest(),
    }
    payload = json.dumps(registration, separators=(',', ':')).encode()
    signature = hmac.digest(key, b'N047 registration v1\0' + payload, 'sha256')
    info.add(PRIV(owner=OWNER, data=signature + payload))
    output = BytesIO(result)
    info.save(output, v1=1, padding=lambda _: 0)
    return output.getvalue(), {
        'frames': len(coverage),
        'watermarked_frames': sum(coverage),
        'payload_bits': sum(coverage) * TAG_BITS,
        'changed_sign_bits': changed,
    }


def suspect_intervals(suspect, rate):
    intervals = []
    for index in suspect:
        if intervals and intervals[-1][1] == index:
            intervals[-1][1] += 1
        else:
            intervals.append([index, index + 1])
    return [
        {'frame_start': start, 'frame_end_exclusive': stop,
         'start_s': round(start * 1152 / rate, 6), 'end_s': round(stop * 1152 / rate, 6)}
        for start, stop in intervals
    ]


def detect(data, key):
    """Verify frame tags when a trusted registration is available."""
    tagged = [frame for frame in read_id3(data).getall('PRIV') if frame.owner == OWNER]
    observed = as_mp3_frames(data)
    first = next(observed, None)
    if first is None:
        raise MP3Error('未找到可验证的 MPEG 音频帧')
    _, first_frame = first
    sample_rate = first_frame.rate
    base = {
        'sample_rate': sample_rate,
        'intervals': [],
    }
    reason = None
    if len(tagged) != 1:
        reason = 'missing_registration'
    else:
        signature, payload = tagged[0].data[:32], tagged[0].data[32:]
        if not hmac.compare_digest(signature, hmac.digest(key, b'N047 registration v1\0' + payload, 'sha256')):
            reason = 'registration_authentication_failed'
    if reason:
        count = 1 + sum(1 for _ in observed)
        return {
            **base, 'status': 'unverified', 'reason': reason, 'frames': count,
            'duration_s': round(count * 1152 / sample_rate, 6),
        }

    registration = json.loads(payload)
    nonce = bytes.fromhex(registration['nonce'])
    covered = base64.b64decode(registration['coverage'])
    suspect = []
    checked = lost = compared_bits = mismatched_bits = 0
    for index, frame in chain((first,), observed):
        if index >= registration['frames']:
            suspect.append(index)
        elif bit_value(covered, index):
            if len(frame.carriers) < TAG_BITS:
                lost += 1
                suspect.append(index)
                continue
            checked += 1
            tag = frame_tag(key, nonce, index, frame)
            errors = sum(bit_value(data, site) != bit_value(tag, pos)
                         for pos, site in enumerate(frame.carriers[:TAG_BITS]))
            compared_bits += TAG_BITS
            mismatched_bits += errors
            if errors:
                suspect.append(index)
    start, end = stream_bounds(data)
    changed = not hmac.compare_digest(sha256(data[start:end]).hexdigest(), registration['audio_sha256'])
    count = index + 1
    return {
        **base,
        'frames': count,
        'duration_s': round(count * 1152 / sample_rate, 6),
        'status': 'changed' if changed or suspect else 'intact',
        'registered_frames': registration['frames'],
        'unmatched_frame_count': abs(count - registration['frames']),
        'frames_verified': checked,
        'frames_without_expected_capacity': lost,
        'watermark_bits_compared': compared_bits,
        'watermark_ber': mismatched_bits / compared_bits if compared_bits else None,
        'mpeg_stream_changed': changed,
        'suspect_frames': len(suspect),
        'intervals': suspect_intervals(suspect, sample_rate),
    }
