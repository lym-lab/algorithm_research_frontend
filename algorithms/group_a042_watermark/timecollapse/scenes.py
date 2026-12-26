import hashlib

import numpy as np

RATE, N = 16000, 128000


def sha(data):
    return hashlib.sha256(data).hexdigest()


def origin(x):
    nonzero = np.flatnonzero(x[:7201])
    if len(nonzero) and 480 <= nonzero[0] <= 7200:
        return int(nonzero[0])
    return 0


def view(x, start):
    return np.pad(x[start:], (0, start)) if start else x


def pcm(x):
    return np.clip(np.rint(x * 32768), -32768, 32767).astype('<i2')


def leading(x, header):
    return np.concatenate((header, x[:-len(header)]))


def payload(seed):
    return np.random.default_rng(seed).integers(0, 2, size=(2, 16)).astype('f4')


def streams(x, truth, d, seed, w):
    zero = np.zeros(d, dtype='<i2')
    floor = pcm(np.random.default_rng(seed + 100).normal(0, .001, d))
    preexisting = x.copy()
    preexisting[:d] = 0
    for pos in (True, False):
        common = pcm(w.embed(x.copy(), truth, 2) if pos else x)
        paused = pcm(w.embed(preexisting.copy(), truth, 2) if pos else preexisting)
        paused[:d] = 0
        yield pos, {'clean': common, 'edit_zero': leading(common, zero),
                    'edit_floor': leading(common, floor), 'native_pause': paused}
