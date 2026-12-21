"""MPEG-1 Layer III side information and big-values sign-bit locations."""

from bisect import bisect_right
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import re
from heapq import nsmallest


class MP3Error(ValueError):
    pass


RATE = (44100, 48000, 32000)
BITRATE = (0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 0)
LONG_BANDS = {
    44100: (0, 4, 8, 12, 16, 20, 24, 30, 36, 44, 52, 62, 74, 90, 110, 134, 162, 196, 238, 288, 342, 418, 576),
    48000: (0, 4, 8, 12, 16, 20, 24, 30, 36, 42, 50, 60, 72, 88, 106, 128, 156, 190, 230, 276, 330, 384, 576),
    32000: (0, 4, 8, 12, 16, 20, 24, 30, 36, 44, 54, 66, 82, 102, 126, 156, 194, 240, 296, 364, 448, 550, 576),
}
SLEN1 = (0, 0, 0, 0, 3, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4)
SLEN2 = (0, 1, 2, 3, 0, 1, 2, 3, 1, 2, 3, 1, 2, 3, 2, 3)
LINBITS = (1, 2, 3, 4, 6, 8, 10, 13, 4, 5, 6, 7, 8, 9, 11, 13)
SIGN_BITS_PER_FRAME = 16
UPSTREAM_TABLES = Path(__file__).resolve().parent.parent / 'upstream/MP3tamperdetection/huffman_tables.m'


class Bits:
    def __init__(self, data, position=0):
        self.data = data
        self.position = position
        self.end = len(data) * 8

    def read(self, width):
        start = self.position
        stop = start + width
        if stop > self.end:
            raise MP3Error('MPEG 数据位超出当前区域')
        self.position = stop
        if width == 1:
            return self.data[start // 8] >> (7 - start % 8) & 1
        if width == 0:
            return 0
        value = int.from_bytes(self.data[start // 8:(stop + 7) // 8], 'big')
        return (value >> ((-stop) % 8)) & ((1 << width) - 1)


@dataclass(frozen=True)
class Granule:
    part_bits: int
    pairs: int
    gain: int
    compress: int
    block_type: int
    mixed: int
    tables: tuple
    boundaries: tuple
    subblock_gain: tuple = (0, 0, 0)
    preflag: int = 0
    scalefac_scale: int = 0
    count1_table: int = 0


@dataclass(frozen=True)
class Region2Coefficient:
    value: int
    logical_sign_bit: int


@dataclass(frozen=True)
class Frame:
    offset: int
    end: int
    rate: int
    channels: int
    side: bytes
    main: bytes
    main_bits: int
    carriers: tuple
    logical_carriers: tuple
    info: bool
    main_data_begin: int
    bitrate: int
    region2: dict | None
    main_byte_offsets: tuple | None
    long_signs: dict | None = None


def read_granule(bits, rate):
    part_bits, pairs, gain, compress = (bits.read(n) for n in (12, 9, 8, 4))
    if pairs > 288:
        raise MP3Error('big_values 超出 MPEG-1 允许范围')
    if bits.read(1):
        block_type, mixed = bits.read(2), bits.read(1)
        if block_type == 0:
            raise MP3Error('无效的窗口切换块类型')
        tables = (bits.read(5), bits.read(5))
        subblock_gain = tuple(bits.read(3) for _ in range(3))
        boundaries = (36,) if block_type == 2 else (LONG_BANDS[rate][8],)
    else:
        block_type, mixed = 0, 0
        subblock_gain = (0, 0, 0)
        tables = tuple(bits.read(5) for _ in range(3))
        region0, region1 = bits.read(4), bits.read(3)
        boundaries = (LONG_BANDS[rate][region0 + 1], LONG_BANDS[rate][min(22, region0 + region1 + 2)])
    return Granule(part_bits, pairs, gain, compress, block_type, mixed, tables, boundaries,
                   subblock_gain, bits.read(1), bits.read(1), bits.read(1))


@lru_cache(maxsize=1)
def huffman_tables():
    """Load the MPEG codewords from the pinned author's MATLAB checkout."""
    if not UPSTREAM_TABLES.is_file():
        raise MP3Error('缺少官方 huffman_tables.m，请先按 README 固定上游版本')
    codes = {}
    source = UPSTREAM_TABLES.read_text(encoding='ascii')
    for line in source.splitlines():
        match = re.match(r'\s*huf_(\d+)\(\d+,:\)\s*=\s*\[([0-9 ]+)\];', line)
        if not match:
            continue
        table = int(match[1])
        x, y, length, *word = map(int, match[2].split())
        if table == 0:
            continue
        code = int(''.join(str(bit) for bit in word[:length]), 2)
        rows = codes.setdefault(table, {})
        if (length, code) in rows:
            raise MP3Error(f'Huffman 表 {table} 有重复码字')
        rows[length, code] = (x, y)
    dimensions = {1: 2, 2: 3, 3: 3, 5: 4, 6: 4, 7: 6, 8: 6, 9: 6,
                  10: 8, 11: 8, 12: 8, 13: 16, 15: 16, 16: 16, 24: 16}
    for table, dimension in dimensions.items():
        if len(codes.get(table, ())) != dimension ** 2:
            raise MP3Error(f'Huffman 表 {table} 不完整')
    return {table: (rows, max(length for length, _ in rows)) for table, rows in codes.items()}


def scale_bits(g, granule_index, scfsi):
    slen1, slen2 = SLEN1[g.compress], SLEN2[g.compress]
    if g.block_type == 2:
        return (17 if g.mixed else 18) * slen1 + 18 * slen2
    lengths = (6 * slen1, 5 * slen1, 5 * slen2, 5 * slen2)
    return sum(length for i, length in enumerate(lengths) if granule_index == 0 or not scfsi & (8 >> i))


def read_signs(reader, granules, channels, scfsi, region2=None, long_signs=None):
    tables = huffman_tables()
    signs = []
    part_start = 0
    for index, g in enumerate(granules):
        reader.end = part_start + g.part_bits
        if reader.end > len(reader.data) * 8:
            raise MP3Error('主数据不足以覆盖声明的 part2_3_length')
        reader.position = part_start
        part_start = reader.end
        if not g.part_bits and not g.pairs:
            continue
        reader.read(scale_bits(g, index // channels, scfsi[index % channels]))
        for pair in range(g.pairs):
            spectral_index = pair * 2
            region = bisect_right(g.boundaries, spectral_index)
            table = g.tables[region]
            if table == 0:
                continue
            base = table if table < 16 else 16 if table < 24 else 24
            if base not in tables:
                raise MP3Error(f'MP3 使用保留的 Huffman 表 {table}')
            codes, maximum = tables[base]
            code = 0
            for length in range(1, maximum + 1):
                code = code * 2 + reader.read(1)
                pair_values = codes.get((length, code))
                if pair_values is not None:
                    break
            else:
                raise MP3Error('无法匹配 big_values Huffman 码字')
            for coefficient, magnitude in enumerate(pair_values):
                if magnitude == 15 and table >= 16:
                    magnitude += reader.read(LINBITS[table - 16])
                if magnitude != 0:
                    # Prefer the highest small coefficients. Their signs occupy one bit each.
                    if magnitude <= 2 and spectral_index >= 24:
                        signs.append((magnitude, -spectral_index - coefficient, g.gain, reader.position))
                    position = reader.position
                    sign = reader.read(1)
                    if long_signs is not None and g.block_type == 0:
                        long_signs[index, spectral_index + coefficient] = sign
                    if region == 2 and region2 is not None:
                        address = (index, spectral_index + coefficient)
                        region2[address] = Region2Coefficient(-magnitude if sign else magnitude, position)
    return tuple(position for _, _, _, position in nsmallest(SIGN_BITS_PER_FRAME, signs))


def stream_bounds(data):
    start, end = 0, len(data)
    if data.startswith(b'ID3'):
        if end < 10 or any(byte > 127 for byte in data[6:10]) or data[3] not in (2, 3, 4):
            raise MP3Error('ID3v2 标头不完整或版本无效')
        start = 10 + sum(byte << (7 * (3 - i)) for i, byte in enumerate(data[6:10]))
        if data[3] == 4 and data[5] & 16:
            start += 10
    if end - start >= 128 and data[-128:-125] == b'TAG':
        end -= 128
    return start, end


def frames(data, *, region2_details=False, long_signs=False, byte_offsets=False):
    offset, stream_end = stream_bounds(data)
    tail = b''
    tail_offsets = []
    segment_bytes = 0
    last_data_end = 0
    configuration = None
    first = True
    while offset + 4 <= stream_end:
        header = int.from_bytes(data[offset:offset + 4], 'big')
        if header >> 17 != 0x7ffd:
            raise MP3Error(f'偏移 {offset} 处未找到 MPEG-1 Layer III 帧')
        rate_index = (header >> 10) & 3
        bitrate = BITRATE[(header >> 12) & 15]
        if rate_index == 3 or not bitrate:
            raise MP3Error('不支持保留采样率或 free-format MP3')
        crc_size = 0 if header & (1 << 16) else 2
        rate = RATE[rate_index]
        channels = 1 if (header >> 6) & 3 == 3 else 2
        if configuration is not None and configuration != (rate, channels):
            raise MP3Error('流中途改变采样率或声道数')
        configuration = (rate, channels)
        side_start = offset + 4 + crc_size
        side_end = side_start + (17 if channels == 1 else 32)
        end = offset + (144000 * bitrate // rate) + ((header >> 9) & 1)
        if end > stream_end or side_end > end:
            raise MP3Error(f'偏移 {offset} 处的 MP3 帧不完整')

        side = data[side_start:side_end]
        bits = Bits(side)
        back = bits.read(9)
        bits.read(5 if channels == 1 else 3)
        scfsi = [bits.read(4) for _ in range(channels)]
        granules = [read_granule(bits, rate) for _ in range(2 * channels)]
        part_bits = sum(granule.part_bits for granule in granules)
        main = data[side_end:end]
        info = first and part_bits == 0 and (
            main[:4] in (b'Info', b'Xing') or data[offset + 36:offset + 40] == b'VBRI'
        )
        if back > len(tail) or (segment_bytes - back) * 8 < last_data_end:
            raise MP3Error(f'偏移 {offset} 处的 bit reservoir 引用无效')
        if part_bits:
            last_data_end = (segment_bytes - back) * 8 + part_bits
        history = tail[len(tail) - back:]
        logical = history + main
        origins = tail_offsets[len(tail_offsets) - back:] + list(range(side_end, end))
        region2 = {} if region2_details else None
        spectrum = {} if long_signs else None
        signs = () if info else read_signs(Bits(logical), granules, channels, scfsi, region2, spectrum)
        physical_signs = tuple(origins[pos // 8] * 8 + pos % 8 for pos in signs)
        yield Frame(offset, end, rate, channels, side, logical, part_bits, physical_signs, signs,
                    info, back, bitrate, region2, tuple(origins) if region2_details or byte_offsets else None, spectrum)
        segment_bytes += len(main)
        tail = (tail + main)[-511:]
        tail_offsets = (tail_offsets + list(range(side_end, end)))[-511:]
        offset = end
        first = False
    if offset != stream_end or first:
        raise MP3Error('音频为空或有未识别的尾部数据')
