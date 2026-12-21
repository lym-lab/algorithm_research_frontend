"""Write re-quantized Layer III spectra using the received side-information budget."""
from bisect import bisect_right
from collections import Counter
from functools import lru_cache
import re

from .hybrid import spectra
from .mp3 import LINBITS, MP3Error, UPSTREAM_TABLES, huffman_tables


@lru_cache(maxsize=1)
def codebooks():
    tables = {0: {(0, 0): ''}}
    for table, (codes, _) in huffman_tables().items():
        tables[table] = {xy: format(word, f'0{width}b') for (width, word), xy in codes.items()}
    return tables


@lru_cache(maxsize=1)
def quad_tables():
    src = UPSTREAM_TABLES.with_name('count1_parser.m').read_text(encoding='ascii')
    rows = re.findall(r'count_tableA\(\d+,1:11\)\s*=\s*\[([01 456]+)\]', src)
    table = {}
    for row in rows:
        values = list(map(int, row.split()))
        index = int(''.join(map(str, values[:4])), 2)
        table[index] = ''.join(map(str, values[5:5+values[4]]))
    if set(table) != set(range(16)):
        raise MP3Error('缺少完整 count1 表')
    return table, {i: format(15-i, '04b') for i in range(16)}


@lru_cache(maxsize=32)
def table_params(number):
    base = number if number < 16 else 16 if number < 24 else 24
    words = codebooks()[base]
    extra = LINBITS[number-16] if number >= 16 else 0
    maximum = max(x for x, _ in words) + (1 << extra) - 1
    return words, extra, maximum


@lru_cache(maxsize=65536)
def pair_word(table, x, y):
    words, extra, _ = table_params(table)
    result = words[min(abs(x), 15), min(abs(y), 15)]
    for value in (x, y):
        if abs(value) >= 15 and extra:
            result += format(abs(value)-15, f'0{extra}b')
        if value:
            result += '1' if value < 0 else '0'
    return result


def pack_part(g, q, budget, counts):
    """Keep the low-frequency prefix if shifted coefficients exceed the budget."""
    words = []
    length = 0
    values = q.tolist()
    finish = 2*g.pairs
    for k in range(0, finish, 2):
        t = g.tables[bisect_right(g.boundaries, k)]
        maximum = table_params(t)[2]
        x, y = values[k], values[k+1]
        if abs(x) > maximum or abs(y) > maximum:
            counts['clipped_pairs'] += 1
            x = max(-maximum, min(x, maximum))
            y = max(-maximum, min(y, maximum))
        word = pair_word(t, x, y)
        words.append(word)
        length += len(word)
    if length > budget:
        counts['over_budget_parts'] += 1
        for p in range(g.pairs-1, -1, -1):
            t = g.tables[bisect_right(g.boundaries, 2*p)]
            zero = pair_word(t, 0, 0)
            if len(zero) < len(words[p]):
                length += len(zero) - len(words[p])
                words[p] = zero
                counts['zeroed_pairs'] += 1
            if length <= budget:
                break
        if length > budget:
            raise MP3Error('重建谱线无法装入当前帧编码预算')
    else:
        table = quad_tables()[g.count1_table]
        for k in range(finish, 573, 4):
            if length == budget:
                break
            group = values[k:k+4]
            mask = sum((v != 0) << (3-j) for j, v in enumerate(group))
            word = table[mask] + ''.join('1' if v < 0 else '0' for v in group if v)
            if length + len(word) > budget:
                counts['count1_truncated_parts'] += 1
                break
            words.append(word)
            length += len(word)
    # A's all-zero word is 1, B's is 1111. A residual partial word is stuffing.
    return ''.join(words) + '1' * (budget-length)


def write_part(target, frame, start, bits):
    if not bits:
        return
    first, end = start//8, (start+len(bits)+7)//8
    positions = frame.main_byte_offsets[first:end]
    if len(positions) != end-first:
        raise MP3Error('写入位置超出逻辑主数据')
    # Boundary bytes can contain bits previously written for another granule.
    old = int.from_bytes(bytes(target[i] for i in positions), 'big')
    shift = end*8-start-len(bits)
    mask = ((1 << len(bits))-1) << shift
    new = ((old & ~mask) | (int(bits, 2) << shift)).to_bytes(end-first, 'big')
    for index, byte in zip(positions, new):
        target[index] = byte


def rebuild(data, audio, pcm, cut=0):
    """No key, reference payload, or original MP3 is used here."""
    target = bytearray(data)
    totals = Counter()
    for number, slot, g, start, end, _, q in spectra(data, audio, pcm, cut):
        totals['parts'] += 1
        totals[f'block_type_{g.block_type}'] += 1
        budget = end-start
        if budget == 0:
            continue
        bits = pack_part(g, q, budget, totals)
        write_part(target, audio[number], start, bits)
    totals['changed_bytes'] = sum(a != b for a, b in zip(target, data))
    return bytes(target), dict(totals)
