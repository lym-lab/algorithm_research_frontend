"""One upload, one reference identity. No shared registry is modified."""
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
import copy
import hashlib
import json

import numpy as np
import soundfile as sf
import torch

from .asv import embed_wav, load_ecapa
from .audio import load_audio
from .feedback import output_feedback
from .speaker import SpeakerRegistry
from .staged_recovery import NativeFeatures, staged_recover
from .vc.adainvc import convert, get_spectrograms, normalize

ASSETS = Path(__file__).with_name('feedback_assets')
OPTIMIZE = ('p238_013', 'p236_016', 'p240_019')
PROBES = ('p226_007', 'p227_008')
PROJECTED = ('vg-fast', 'vg-feedback', 'vg-adaptive')
UPLOAD = 'upload'


@lru_cache(maxsize=1)
def reference_data():
    data = json.loads((ASSETS / 'reference.json').read_text(encoding='utf8'))
    for name in OPTIMIZE + PROBES:
        f = ASSETS / (name + '.wav')
        if hashlib.sha256(f.read_bytes()).hexdigest() != data['sha256'][f.name]:
            raise RuntimeError('Feedback sample checksum mismatch')
    return data


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def upload_pipeline(pipe, path):
    """Use the actual recording, not the closest registered person, as the anchor."""
    import librosa
    wave = load_audio(path, pipe.pp['sample_rate'])
    crop, _ = librosa.effects.trim(wave, top_db=pipe.pp['top_db'])
    if len(crop) <= pipe.pp['n_fft'] // 2:
        raise ValueError('有效语音太短，请上传连续讲话的录音')
    if pipe._ecapa is None:
        pipe._ecapa = load_ecapa(device=pipe.device, savedir=pipe._ecapa_dir)
    anchor = embed_wav(pipe._ecapa, wave, pipe.pp['sample_rate'])
    with torch.no_grad():
        features = NativeFeatures(pipe.pp, pipe.attr).to(pipe.device)
        target = pipe.model.speaker_encoder(features(torch.as_tensor(crop, device=pipe.device)))
    local = copy.copy(pipe)
    local._eval_embs = np.vstack((pipe._eval_embs, anchor))
    local.eval_registry = SpeakerRegistry(local._eval_embs, [*pipe.eval_registry.names, UPLOAD]).to(pipe.device)
    local.attack_registry = SpeakerRegistry(np.vstack((pipe.attack_registry.embeddings.cpu().numpy(),
                                            target.cpu().numpy())), [*pipe.speakers, UPLOAD]).to(pipe.device)
    return local


@torch.no_grad()
def mel(pipe, path):
    spec, _ = get_spectrograms(str(path), **pipe.pp)
    return torch.as_tensor(normalize(spec, pipe.attr), device=pipe.device).T[None]


def decision(base, candidate, adaptive=False):
    if adaptive:
        keep_min, gain = max(.04, base['keep'] - .085), .08
    else:
        keep_min, gain = max(0., base['keep'] - .12), .02
    if candidate['keep'] <= keep_min:
        return 'identity'
    if candidate['value'] >= base['value'] - gain:
        return 'insufficient'
    return 'accepted'


def assess(pipe, registry, own, full, interval, protected, folder):
    def margin(path):
        wave, sr = sf.read(path, dtype='float32')
        scores = registry @ unit(embed_wav(pipe._ecapa, wave, sr))
        return float(scores[own] - np.delete(scores, own).max())

    wave = full.copy()
    wave[slice(*interval)] = protected
    path = folder / 'candidate.wav'
    sf.write(path, wave, pipe.pp['sample_rate'], subtype='PCM_16')
    keep = margin(path)
    probes = []
    for name in PROBES:
        out = folder / 'probe.wav'
        convert(pipe.model, pipe.config, pipe.attr, str(ASSETS / (name + '.wav')),
                str(path), str(out), pipe.device)
        probes.append(margin(out))
    return dict(keep=keep, probes=probes, value=.6 * max(probes) + .2 * sum(probes))


def project(pipe, owner, adv_path, custom, crop, full, interval, theta, peak, method,
            iters1, iters2, eps, stage):
    data = reference_data()
    name = None
    if custom:
        with torch.no_grad():
            target = pipe.model.speaker_encoder(mel(pipe, adv_path)).cpu().numpy()
    else:
        name = data['targets'].get(owner) or pipe.least_likely(owner)
        target = np.asarray([data['means'][name]], dtype=np.float32)
    stage('音色优化')
    baseline, trace = staged_recover(
        pipe.model, crop, target, [], theta, peak, pipe.attr, pipe.pp,
        strong_steps=iters1, conceal_steps=iters2, peak_limit=2*eps,
        callback=lambda phase, _: stage('谱投影') if phase == 'strong' else None)
    info = dict(selected='vg-fast', snr_floor_db=20., relaxed_db=0.,
                target_source='custom' if custom else name, decisions={})
    if method == 'vg-fast':
        return baseline, info, trace['trace']
    if pipe._ecapa is None:
        pipe._ecapa = load_ecapa(device=pipe.device, savedir=pipe._ecapa_dir)
    registry = unit(pipe._eval_embs)
    own = pipe.eval_registry.names.index(owner)
    # Match the trial's PCM16 round trip between screening stages.
    def pcm(x):
        return (np.clip(np.floor(x * 32768.), -32768, 32767) / 32768.).astype(np.float32)
    best = pcm(baseline)
    contents = None
    with TemporaryDirectory(prefix='voiceguard-probe-') as tmp:
        def evaluate(signal):
            return assess(pipe, registry, own, full, interval, signal, Path(tmp))
        stage('试合成与声纹检查')
        scores = evaluate(best)
        info['baseline'] = scores
        for mode in PROJECTED[1:PROJECTED.index(method)+1]:
            adaptive = mode == 'vg-adaptive'
            name = '自适应预算' if adaptive else '合成反馈'
            skip = scores['value'] < -.15 if adaptive else max(scores['probes']) <= -.035
            if skip:
                info['decisions'][mode] = dict(status='skipped', steps=0)
                continue
            stage(name)
            db = float(np.clip(4 + 12*scores['value'], 2, 5)) if adaptive else 0.
            if contents is None:
                with torch.no_grad():
                    contents = [pipe.model.content_encoder(mel(pipe, ASSETS / (u + '.wav')))[0]
                                for u in OPTIMIZE]
            candidate = output_feedback(pipe.model, pipe.pp, pipe.attr, pipe._ecapa, registry,
                                        own, crop, best, theta, peak, relax_db=db,
                                        contents=contents, peak_limit=2*eps)
            stage(name + '复核')
            candidate = pcm(candidate)
            trial = evaluate(candidate)
            status = decision(scores, trial, adaptive)
            info['decisions'][mode] = dict(status=status, steps=60, relaxed_db=db, **trial)
            if status == 'accepted':
                best, scores = candidate, trial
                info.update(selected=mode, snr_floor_db=20.-db, relaxed_db=db)
    return best, info, trace['trace']
