"""AdaIN-VC baseline and projection for the paired holdout study."""
from pathlib import Path
import sys
import soundfile as sf
import torch, librosa

sys.path.insert(0, str(Path.cwd()))
from vguard.audio import load_audio, restore_protected_crop
from vguard.masking import generate_th
from vguard.metrics.staged import gates
from vguard.run_state import utterance_seed, write_json
from vguard.staged_recovery import staged_recover
from vguard.vc.adainvc import convert

ROOT = Path('outputs/expanded_20261212')
PARENT = Path('docs/evidence/2026-11-09-discriminant-blend/protocol.json')


def audio(u):
    name = Path(u.split('_')[0]) / (u + '.wav')
    extra = ROOT / 'VCTK22' / name
    return extra if extra.exists() else Path('data/VCTK22') / name


def run_case(work, u, model, config, attr, bank, parent, evaluator, protocol, sr, pp):
    full = load_audio(audio(u), sr)
    crop, interval = librosa.effects.trim(full, top_db=pp['top_db'])
    theta, psd = generate_th(crop, sr, pp['n_fft'], pp['hop_length'], pp['win_length'])
    text = audio(u).with_suffix('.txt').read_text().strip()
    target = parent['target_map'][u.split('_')[0]]
    exemplars = bank['exemplars'][list(bank['names']).index(target)]
    rows = []
    controls = {}
    for profile in [None]+protocol['profiles']:
        output = work / ('clean' if profile is None else str(profile))
        output.mkdir(exist_ok=True)
        wav = output/'reference.wav'
        value = full
        if profile is not None:
            torch.manual_seed(utterance_seed(protocol['seed'],u))
            optimized, trace = staged_recover(model,crop,exemplars,[],theta,psd,attr,pp,
                strong_steps=protocol['strong_steps'],conceal_steps=protocol['conceal_steps'],
                final_snr_db=profile)
            value = restore_protected_crop(full,crop,optimized,*map(int,interval))
            write_json(output/'optimization.json',trace)
        sf.write(wav, value, sr, subtype='PCM_16')
        score = evaluator.score(wav, text)
        if profile is None: original = score
        for c in protocol['contents']:
            path = output/(c+'.wav')
            torch.manual_seed(utterance_seed(protocol['seed'],u+':'+c))
            convert(model,config,attr,str(audio(c)),str(wav),str(path),'cuda')
            converted = evaluator.score(path,audio(c).with_suffix('.txt').read_text().strip())
            if profile is None:
                controls[c] = converted
            else:
                rows.append(dict(utterance=u,content=c,profile=str(profile),original=original,
                    clean_vc=controls[c],defended=score,protected_vc=converted,
                    gates=gates(u,original,controls[c],score,converted)))
    write_json(work/'rows.json',rows)
