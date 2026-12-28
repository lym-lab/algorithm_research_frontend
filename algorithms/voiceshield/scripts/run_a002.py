"""Mimic Blocker, official Generator with SoundFile mono WAV I/O."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter, time_ns
import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT/'projects/Mimic-Blocker/model'
HASHES = {'hubert': '6353b78cf327a17b301562fce19b1fd96cc08cf0', 'wavlm': '6fe1353ba83713d1102245d1614a19c90a128fa0'}


def course_audio(x, mixed, y, rate):
    """Encode the actual clamped model result, including saturated cases."""
    from base64 import b64encode
    from io import BytesIO
    if y.shape != x.shape or not np.isfinite(mixed).all() or not np.isfinite(y).all():
        raise ValueError('Invalid model output')
    # Explicit nearest PCM16 quantization, matching the official sample comparison.
    pcm = np.clip(np.rint(y * 32768), -32768, 32767).astype(np.int16)
    stream = BytesIO()
    sf.write(stream, pcm, rate, format='WAV', subtype='PCM_16')
    stream.seek(0)
    saved, sr = sf.read(stream, dtype='int16')
    if sr != rate or not np.array_equal(saved, pcm):
        raise ValueError('Invalid course WAV read-back')
    return dict(audio=b64encode(stream.getvalue()).decode('ascii'),
                dc_offset=float(y.mean(dtype=np.float64) - x.mean(dtype=np.float64)),
                clipped_fraction=float(np.mean(np.abs(mixed) > 1)))


def run(source, variant, diagnostic=False, *, course=False):
    sys.path.insert(0, str(MODEL))
    from model import Generator
    x, rate = sf.read(source, dtype='float32')
    if x.ndim != 1 or not np.isfinite(x).all() or not np.any(x) or len(x)>rate*30:
        raise ValueError('Expected non-silent finite mono audio <= 30 s')
    weight = MODEL/'checkpoints'/f'generator_{variant}.pth'
    blob = weight.read_bytes()
    if hashlib.sha1(f'blob {len(blob)}\0'.encode()+blob).hexdigest()!=HASHES[variant]:
        raise ValueError('Checkpoint differs from upstream')
    net = Generator()
    net.load_state_dict(torch.load(weight, map_location='cpu', weights_only=True), strict=True)
    net.eval()
    wave = torch.from_numpy(x)[None,None,:]
    start = perf_counter()
    trace = {}
    def capture(layer, inputs, output):
        logits = inputs[0]
        trace.update(pre_tanh_min=float(logits.min()), pre_tanh_max=float(logits.max()),
                     noise_min=float(output.min()), noise_max=float(output.max()),
                     saturated_fraction=float((output.abs()==1).float().mean()))
    handle = net.model[-1].register_forward_hook(capture)
    with torch.inference_mode():
        noise = net(wave)
        mixed = wave + noise*0.7
        y = torch.clamp(mixed, -1, 1)[0,0].numpy()
    handle.remove()
    elapsed = perf_counter()-start
    span=trace['noise_max']-trace['noise_min']
    # Reject generator variation smaller than one PCM16 level after mixing.
    near_constant=0 < span*0.7 < 1/32768
    if diagnostic or course:
        if course:
            trace.update(course_audio(x, mixed[0,0].numpy(), y, rate))
        print(json.dumps(dict(variant=variant, rate=rate, frames=len(x), forward_seconds=elapsed,
                              constant=span==0, near_constant=near_constant, **trace),allow_nan=False))
        return 0
    print(trace)
    if not np.isfinite(y).all() or y.shape != x.shape:
        raise ValueError('Invalid output')
    dest = ROOT/'results/A002'/variant/str(time_ns())
    dest.mkdir(parents=True)
    if span==0 or near_constant or not np.isfinite(list(trace.values())).all():
        report = dict(status='rejected', variant=variant, reason='near-constant generator output' if near_constant else 'constant or nonfinite generator output', frames=len(x), rate=rate, source=source.name, input_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), torch=torch.__version__, **trace)
        (dest/'diagnostic.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        print('Rejected; no audio written:', dest.relative_to(ROOT))
        return 3
    sf.write(dest/'processed.wav', y, rate, subtype='PCM_16')
    saved, sr = sf.read(dest/'processed.wav')
    if sr!=rate or saved.shape!=x.shape or np.array_equal(x,saved):
        raise ValueError('Invalid read-back')
    diff = saved-x
    metrics = dict(variant=variant, source=source.name, torch=torch.__version__, rate=sr, frames=len(saved), seconds=len(saved)/sr, forward_seconds=elapsed, rms_change=float(np.sqrt(np.mean(diff**2))), snr_db=float(10*np.log10(np.sum(x.astype(float)**2)/np.sum(diff**2))), input_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    text = json.dumps(metrics, indent=2, allow_nan=False)
    (dest/'metrics.json').write_text(text,encoding='utf-8')
    print(dest.relative_to(ROOT), text)


if __name__=='__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--audio',type=Path,default=ROOT/'results/lesson02/resample_16k.wav')
    ap.add_argument('--variant',choices=HASHES,default='wavlm')
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument('--stdin-diagnostic', action='store_true')
    mode.add_argument('--stdin-course', action='store_true')
    args = ap.parse_args()
    torch.set_num_threads(4)
    if args.stdin_diagnostic or args.stdin_course:
        from io import BytesIO
        sys.exit(run(BytesIO(sys.stdin.buffer.read()), args.variant,
                     diagnostic=args.stdin_diagnostic, course=args.stdin_course))
    sys.exit(run(args.audio,args.variant))
