"""Three paired 8-second receivers for observed mono PCM16, with shared scores."""

from time import perf_counter

import numpy as np
import torch

from timecollapse.data import make_features
from timecollapse.watermarkers import PATTERN

from .scenes import N, origin, sha, view

ARMS = ('origin0', 'v1_blind', 'v2_guard')


def select_shift(t, sync_0, sync_t):
    k0 = int(np.count_nonzero(((sync_0 >= .5) == PATTERN).all(axis=1)))
    kt = int(np.count_nonzero(((sync_t >= .5) == PATTERN).all(axis=1)))
    return (t if kt >= 3 and kt - k0 >= 2 else 0), k0, kt


class ArmDecoder:
    def __init__(self, model, cfg, marker):
        if (cfg.messages, cfg.duration, cfg.slot_seconds) != (2, 8, 2):
            raise ValueError('expected the 8-second ABAB decoder configuration')
        self.model, self.cfg, self.marker = model, cfg, marker
        self.device = next(model.parameters()).device
        self.scores = {}
        self.predictions = {}

    def read(self, pcm, timings):
        key = sha(pcm.tobytes())
        if key not in self.scores:
            signal = pcm.astype(np.float32) / 32768
            start = perf_counter()
            self.scores[key] = self.marker.soft_read(signal)
            timings.append({'input_pcm_sha256': key, 'seconds': perf_counter() - start})
        return key

    def predict(self, key, timings):
        if key not in self.predictions:
            started = perf_counter()
            cfg = self.cfg
            features = make_features(self.scores[key], cfg.messages, cfg.slot_seconds,
                                     cfg.model.slot_flags)
            logits = self.model(torch.as_tensor(features, device=self.device)[None])
            self.predictions[key] = {
                'input_pcm_sha256': key,
                'messages': (logits['payload'][0] >= 0).int().cpu().tolist(),
                'presence_score': float(logits['presence'].sigmoid()[0]),
            }
            timings.append({'input_pcm_sha256': key, 'seconds': perf_counter() - started})
        return self.predictions[key]

    @torch.inference_mode()
    def decode(self, observed):
        observed = np.asarray(observed)
        if observed.shape != (N,) or observed.dtype.kind != 'i' or observed.dtype.itemsize != 2:
            raise ValueError('expected 128000 mono PCM16 samples at 16 kHz')
        observed = np.ascontiguousarray(observed, dtype='<i2')
        t = origin(observed)
        soft, head = [], []
        key0 = self.read(observed, soft)
        kt = k0 = sync = gate_seconds = None
        selected = 0
        keyt = key0
        if t:
            keyt = self.read(view(observed, t), soft)
            start = perf_counter()
            sync0 = self.scores[key0][1:7, :16]
            synct = self.scores[keyt][1:7, :16]
            selected, k0, kt = select_shift(t, sync0, synct)
            gate_seconds = perf_counter() - start
            sync = {'origin0': sync0.tolist(), 'shifted': synct.tolist()}
        arm0 = {'start_samples': 0, **self.predict(key0, head)}
        armt = {'start_samples': t, **self.predict(keyt, head)} if t else arm0
        return {
            'candidate_samples': t, 'selected_samples': selected,
            'K_0': k0, 'K_t': kt, 'sync_scores': sync,
            'arms': dict(zip(ARMS, (arm0, armt, armt if selected else arm0), strict=True)),
            'work': {'soft_read': soft, 'conformer': head, 'gate_seconds': gate_seconds},
        }


def decode_arms(observed, model, cfg, marker):
    """Decode one 128000-sample PCM16 ndarray; K_0 and K_t are None without a candidate."""
    return ArmDecoder(model, cfg, marker).decode(observed)
