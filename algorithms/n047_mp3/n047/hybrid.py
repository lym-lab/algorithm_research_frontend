"""MPEG-1 Layer III analysis on the decoder's untrimmed PCM timeline.

The analysis kernels are normalized transposes of the pinned decoder's
filterbank.m, fill_windows.m, IMDCT.m and alias_reduction.m. No encoder
delay is added here. Samples that a finite decoder never emitted are zero.
"""
from functools import lru_cache
import re
import subprocess

import numpy as np

from .mp3 import (Bits, LONG_BANDS, MP3Error, SLEN1, SLEN2, UPSTREAM_TABLES,
                  read_granule, scale_bits)

SHORT = {
    44100: (0, 4, 8, 12, 16, 22, 30, 40, 52, 66, 84, 106, 136, 192),
    48000: (0, 4, 8, 12, 16, 22, 28, 38, 50, 64, 80, 100, 126, 192),
    32000: (0, 4, 8, 12, 16, 22, 30, 42, 58, 78, 104, 138, 180, 192),
}
PRETAB = np.array([0]*11 + [1, 1, 1, 1, 2, 2, 3, 3, 3, 2, 0])
ALIAS = np.array([-0.6, -0.535, -0.33, -0.185, -0.095, -0.041, -0.0142, -0.0037])
CS = 1 / np.sqrt(1 + ALIAS**2)
CA = ALIAS * CS


def raw_decode(data, audio, ffmpeg='ffmpeg'):
    """Drop Info/Xing before decoding so gapless trimming cannot shift the grid."""
    if not audio:
        raise MP3Error('缺少 MPEG 音频帧')
    stream = data[audio[0].offset:audio[-1].end]
    try:
        raw = subprocess.run([ffmpeg, '-v', 'error', '-xerror', '-f', 'mp3', '-i', 'pipe:0',
                              '-f', 'f32le', 'pipe:1'], input=stream, capture_output=True,
                             timeout=180, check=True).stdout
    except subprocess.CalledProcessError as exc:
        raise MP3Error(exc.stderr.decode(errors='replace')) from exc
    pcm = np.frombuffer(raw, dtype='<f4').reshape(-1, audio[0].channels)
    if len(pcm) != len(audio)*1152 or not np.isfinite(pcm).all():
        raise MP3Error('解码采样数与无裁剪 MPEG 帧网格不一致')
    return pcm


@lru_cache(maxsize=1)
def analysis_kernel():
    table = UPSTREAM_TABLES.with_name('fill_D.m').read_text(encoding='ascii')
    rows = re.findall(r'D\(\s*(\d+)\s*\)\s*=\s*([-.\d]+)', table)
    if [int(row[0]) for row in rows] != list(range(1, 513)):
        raise MP3Error('需要固定上游版本的 fill_D.m 中的 512 项合成窗')
    window = np.array([float(row[1]) for row in rows])
    index = np.arange(512) % 64
    return window[:, None] * np.cos(np.pi/64 * (index[:, None]+16) *
                                    (2*np.arange(32)+1)) / 32


def polyphase(pcm, count, cut=0):
    """Return (time slot, channel, subband) including 18 slots of lookahead."""
    if cut < 0 or cut >= len(pcm):
        raise MP3Error('裁剪点超出 PCM 范围')
    slots = count*18 + 18
    samples = np.zeros(((slots + 15)*32, pcm.shape[1]))
    used = min(len(samples), len(pcm)-cut)
    samples[:used] = pcm[cut:cut+used]
    # Even and odd rows of the 16x32 window sum to the two cosine halves.
    blocks = samples.reshape(slots+15, 32, -1)
    w = analysis_kernel().reshape(16, 32, 32)
    subbands = np.zeros((slots, pcm.shape[1], 32))
    for j in range(16):
        subbands += blocks[j:j+slots].transpose(0, 2, 1) @ w[j]
    subbands[1::2, :, 1::2] *= -1
    return subbands


@lru_cache(maxsize=4)
def transform(kind):
    size = 6 if kind == 2 else 18
    t = np.arange(2*size)
    win = np.sin(np.pi/(2*size) * (t + 0.5))
    if kind in (1, 3):
        win[18:24] = 1.
        win[24:30] = np.sin(np.pi/12 * (np.arange(6)+6.5))
        win[30:] = 0.
        if kind == 3:
            win = win[::-1]
    basis = np.cos(np.pi/(4*size) * (2*t[:, None]+1+size) * (2*np.arange(size)+1))
    return win[:, None] * basis * (2/size)


def mdct(block, granule):
    """Transform a 36x32 subband block and invert the decoder alias rotations."""
    kind = granule.block_type
    long_bands = 32 if kind != 2 else (2 if granule.mixed else 0)
    output = np.empty((32, 18))
    if long_bands:
        output[:long_bands] = block[:, :long_bands].T @ transform(0 if kind == 2 else kind)
        left = output[:long_bands-1, 17:9:-1]
        right = output[1:long_bands, :8]
        left[:], right[:] = CS*left + CA*right, CS*right - CA*left
    if kind == 2:
        for i in range(3):
            output[long_bands:, i::3] = block[6+i*6:18+i*6, long_bands:].T @ transform(2)
    return output.ravel()


@lru_cache(maxsize=12)
def band_map(rate, short, mixed):
    """Line permutation from interleaved MDCT order to Huffman order."""
    nlong = 22 if not short else (8 if mixed else 0)
    first = LONG_BANDS[rate][nlong]
    order = list(range(first))
    widths = np.diff(LONG_BANDS[rate])[:nlong].tolist()
    if short:
        for a, b in list(zip(SHORT[rate], SHORT[rate][1:]))[3 if mixed else 0:]:
            for window in range(3):
                order.extend(range(3*a+window, 3*b+window, 3))
                widths.append(b-a)
    return np.array(order), np.array(widths), nlong


def scales(reader, granule, reuse, previous, rate):
    """Read transmitted MPEG-1 scalefactors and expand the dequantization exponent."""
    g = granule
    start = reader.position
    one, two = SLEN1[g.compress], SLEN2[g.compress]
    order, widths, nlong = band_map(rate, g.block_type == 2, bool(g.mixed))
    if g.block_type == 2:
        factors = [reader.read(one) for _ in range(17 if g.mixed else 18)]
        factors += [reader.read(two) for _ in range(18)] + [0]*3
    else:
        factors = []
        for group, length in enumerate((6, 5, 5, 5)):
            if previous is not None and reuse & (8 >> group):
                factors.extend(previous[len(factors):len(factors)+length])
            else:
                factors.extend(reader.read(one if group < 2 else two) for _ in range(length))
        factors.append(0)
    if reader.position-start != scale_bits(g, int(previous is not None), reuse):
        raise MP3Error('比例因子位长不匹配')
    attenuation = np.array(factors, dtype=float)
    attenuation[:nlong] += g.preflag * PRETAB[:nlong]
    attenuation *= (1 + g.scalefac_scale)/2
    if g.block_type == 2:
        attenuation[nlong:] += np.tile(2*np.array(g.subblock_gain), (len(factors)-nlong)//3)
    exponents = np.repeat((g.gain-210)/4 - attenuation, widths)
    return factors, order, exponents


def frame_parameters(frame):
    side = Bits(frame.side, 9 + (5 if frame.channels == 1 else 3))
    reuse = [side.read(4) for _ in range(frame.channels)]
    prev = [None] * frame.channels
    offset = 0
    for slot in range(2*frame.channels):
        g = read_granule(side, frame.rate)
        reader = Bits(frame.main, offset)
        reader.end = offset + g.part_bits
        ch = slot % frame.channels
        prev[ch], order, exponent = scales(reader, g, reuse[ch], prev[ch], frame.rate)
        yield g, reader.position, reader.end, order, exponent
        offset = reader.end


def requantize(values, exponent):
    """Rounded inverse power law in MP3_double_encoding_detector.m (step 2)."""
    absolute = (np.abs(values)*np.exp2(-exponent))**0.75
    return (np.sign(values) * np.floor(absolute + 0.5)).astype(np.int64)


def spectra(data, audio, pcm, cut=0):
    sub = polyphase(pcm, len(audio)*2, cut)
    for number, frame in enumerate(audio):
        header = data[frame.offset+3]
        joint = header >> 6 == 1
        if joint and header & 0x10:
            raise MP3Error('此实验不支持强度立体声')
        params = list(frame_parameters(frame))
        for granule in range(2):
            begin = (2*number+granule)*18
            block = sub[begin:begin+36]
            if joint and header & 0x20:
                block = np.stack((block[:, 0]+block[:, 1], block[:, 0]-block[:, 1]), axis=1) / np.sqrt(2)
            for ch in range(frame.channels):
                slot = granule*frame.channels + ch
                g, start, end, order, exponent = params[slot]
                values = mdct(block[:, ch], g)[order]
                yield number, slot, g, start, end, values, requantize(values, exponent)
