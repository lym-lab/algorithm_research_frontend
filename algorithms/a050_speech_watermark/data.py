# dev-clean划分训练/验证集，test-clean做测试集
import argparse
import os
import random
import pickle

import numpy as np
import soundfile as sf
import torch

from model import SEG_LEN


def read_speakers(root):
    gender = {}
    for line in open(os.path.join(root, 'SPEAKERS.TXT'), encoding='utf8'):
        if line.startswith(';'):
            continue
        p = [s.strip() for s in line.split('|')]
        gender[p[0]] = p[1]
    return gender


def load_split(root, split, speakers, max_per_spk=None):
    utts = []
    for spk in speakers:
        files = []
        for dp, _, fs in os.walk(os.path.join(root, split, spk)):
            files += [os.path.join(dp, f) for f in fs if f.endswith('.flac')]
        files.sort()
        if max_per_spk:
            random.Random(int(spk)).shuffle(files)
            files = files[:max_per_spk]
        for f in files:
            x, sr = sf.read(f, dtype='int16')
            assert sr == 16000
            if len(x) > SEG_LEN + 100:
                utts.append(x)
    return utts


def prepare(root, out):
    g = read_speakers(root)
    dev = sorted(os.listdir(os.path.join(root, 'dev-clean')))
    test = sorted(os.listdir(os.path.join(root, 'test-clean')))
    # 验证集4男4女
    m = [s for s in dev if g[s] == 'M']
    f = [s for s in dev if g[s] == 'F']
    val_spk = m[:4] + f[:4]
    train_spk = [s for s in dev if s not in val_spk]
    data = {
        'train': load_split(root, 'dev-clean', train_spk),
        'val': load_split(root, 'dev-clean', val_spk, max_per_spk=40),
        'test': load_split(root, 'test-clean', test, max_per_spk=9),
    }
    for k, v in data.items():
        print(k, len(v), 'utts', '%.2f h' % (sum(len(x) for x in v) / 16000 / 3600))
    with open(out, 'wb') as fp:
        pickle.dump(data, fp)


def load_data(path):
    with open(path, 'rb') as fp:
        return pickle.load(fp)


class SegmentSampler:
    def __init__(self, utts, utt_per_batch=10, seed=0):
        self.utts = utts
        self.n = utt_per_batch
        self.rng = random.Random(seed)

    def __len__(self):
        return len(self.utts) // self.n

    def __iter__(self):
        idx = list(range(len(self.utts)))
        self.rng.shuffle(idx)
        for b in range(len(self)):
            segs = []
            for i in idx[b * self.n:(b + 1) * self.n]:
                x = self.utts[i]
                for _ in range(self.rng.randint(3, 5)):
                    s = self.rng.randint(0, len(x) - SEG_LEN)
                    segs.append(x[s:s + SEG_LEN])
            yield torch.from_numpy(np.stack(segs).astype(np.float32) / 32768)


def fixed_segments(utts, per_utt=2, seed=1):
    rng = random.Random(seed)
    segs = []
    for x in utts:
        for _ in range(per_utt):
            s = rng.randint(0, len(x) - SEG_LEN)
            segs.append(x[s:s + SEG_LEN])
    return torch.from_numpy(np.stack(segs).astype(np.float32) / 32768)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='data/LibriSpeech')
    ap.add_argument('--out', default='data/libri.pkl')
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    prepare(a.root, a.out)
