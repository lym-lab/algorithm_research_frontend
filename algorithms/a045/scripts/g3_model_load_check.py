"""G3: load each model independently and report timing, peak RSS and shapes.

Each step runs in its own subprocess so the recorded peak memory belongs to
that step alone; a failure stops that step without hiding it behind a later
success. Nothing here produces watermark results — it only proves the four
checkpoints can be loaded and what their output contract is.
"""
import argparse
import json
import subprocess
import sys
import time

HIST = "/root/research/history-cebe3e6/src"
WEIGHTS = "/root/research/A045-reproduction/weights"


CHECKS = {
    "audioseal": """
import torch, time, json, sys
sys.path.insert(0, SRC)
torch.set_num_threads(2)
real_load = torch.load
def guarded(*a, **k):
    if k.get('weights_only', None) is False:
        raise AssertionError('unrestricted torch.load reached the G3 path')
    return real_load(*a, **k)
torch.load = guarded
torch.hub.load_state_dict_from_url = lambda *a, **k: (_ for _ in ()).throw(
    AssertionError('torch.hub reached; the converted route must load locally'))
from audioseal import AudioSeal
t0 = time.time()
gen = AudioSeal.load_generator(f'{WEIGHTS}/converted/generator_base.restricted.pt', nbits=16).to('cpu').eval()
det = AudioSeal.load_detector(f'{WEIGHTS}/converted/detector_base.restricted.pt', nbits=16).to('cpu').eval()
n_par = sum(p.numel() for p in gen.parameters()) + sum(p.numel() for p in det.parameters())
adapted = AudioSeal.load_generator(f'{WEIGHTS}/converted/generator_base.restricted.pt', nbits=16).to('cpu').eval()
gs = torch.load(f'{WEIGHTS}/generator.pt', map_location='cpu', weights_only=True)
adapted.load_state_dict(gs)
detector = AudioSeal.load_detector(f'{WEIGHTS}/converted/detector_base.restricted.pt', nbits=16).to('cpu').eval()
detector.load_state_dict(torch.load(f'{WEIGHTS}/detector.pt', map_location='cpu', weights_only=True))
ok_gen = (set(gs.keys()) == set(adapted.state_dict().keys()))
res = dict(load_s=round(time.time()-t0, 2),
           generator_n_params=sum(p.numel() for p in gen.parameters()),
           detector_n_params=sum(p.numel() for p in det.parameters()),
           adapted_generator_n_params=sum(p.numel() for p in adapted.parameters()),
           state_dict_keys_match=ok_gen,
           loaded_from='converted local checkpoints',
           weights_only_supported=True,
           unrestricted_load_or_hub='not reached')
print(json.dumps(res))
""",
    "perth": """
import torch, time, json, sys
sys.path.insert(0, SRC)
torch.set_num_threads(2)
import perth
t0 = time.time()
pm = perth.PerthImplicitWatermarker(device='cpu')
pm.perth_net.eval()
p = next(pm.perth_net.parameters())
res = dict(load_s=round(time.time()-t0, 2),
           device_of_first_param=str(p.device),
           dtype=str(p.dtype),
           n_params=sum(q.numel() for q in pm.perth_net.parameters()),
           internal_sample_rate=getattr(pm, 'sample_rate', None),
           has_apply=bool(hasattr(pm, 'apply_watermark')),
           has_detect=bool(hasattr(pm, 'detect_watermark')))
print(json.dumps(res))
""",
    "masknet": """
import torch, json, sys, time
from pathlib import Path
sys.path.insert(0, SRC)
torch.set_num_threads(2)
from audioseal_st.models import MaskNet
cfg = json.loads(Path('/root/research/history-cebe3e6/configs/masknet.json').read_text())
t0 = time.time()
net = MaskNet(**cfg).to('cpu').eval()
sd = torch.load(f'{WEIGHTS}/masknet.pt', map_location='cpu', weights_only=True)
missing = net.load_state_dict(sd, strict=True)
n_par = sum(p.numel() for p in net.parameters())
res = dict(load_s=round(time.time()-t0, 3), config=cfg,
           n_params=n_par, checkpoint_tensors=len(sd),
           strict_load='no exception raised',
           load_report={'missing_keys': list(missing.missing_keys),
                        'unexpected_keys': list(missing.unexpected_keys)},
           param_bytes=sum(p.numel()*p.element_size() for p in net.parameters()))
print(json.dumps(res))
""",
    "masknet_contract": """
import torch, json, sys
from pathlib import Path
sys.path.insert(0, SRC)
torch.set_num_threads(2)
from audioseal_st.models import MaskNet
cfg = json.loads(Path('/root/research/history-cebe3e6/configs/masknet.json').read_text())
net = MaskNet(**cfg).to('cpu').eval()
net.load_state_dict(torch.load(f'{WEIGHTS}/masknet.pt', map_location='cpu', weights_only=True), strict=True)
x = torch.zeros(1, 1, 16000)
with torch.inference_mode():
    m = net(x)
    lengths = {}
    for n in (8000, 16000, 16001, 48000):
        mm = net(torch.zeros(1, 1, n))
        lengths[str(n)] = list(mm.shape)
res = dict(input_shape=[1, 1, 16000], output_shape=list(m.shape),
           output_min=float(m.min()), output_max=float(m.max()),
           output_mean=float(m.mean()),
           dtype=str(m.dtype), requires_grad=False,
           shape_is_length_preserving=lengths,
           batch2=list(net(torch.zeros(2, 1, 16000)).shape))
print(json.dumps(res))
""",
}


PREAMBLE = f"""SRC = {HIST!r}
WEIGHTS = {WEIGHTS!r}
"""

POSTAMBLE = """
import resource
print("PEAK_MB", round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1))
"""


def run(name):
    code = PREAMBLE + CHECKS[name] + POSTAMBLE
    t0 = time.time()
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    elapsed = time.time() - t0
    lines = proc.stdout.strip().splitlines()
    peak = next((float(l.split()[1]) for l in lines if l.startswith("PEAK_MB")), None)
    payload = next((l for l in lines if l.startswith("{")), None)
    return {
        "check": name,
        "returncode": proc.returncode,
        "wall_s": round(elapsed, 2),
        "peak_rss_mb": peak,
        "result": json.loads(payload) if proc.returncode == 0 and payload else None,
        "stderr_tail": None if proc.returncode == 0 else proc.stderr.strip()[-1200:],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=sorted(CHECKS))
    ap.add_argument("--output", type=str, default=None)
    args = ap.parse_args()
    names = [args.only] if args.only else list(CHECKS)
    rows = []
    for n in names:
        row = run(n)
        rows.append(row)
        print(f"[{row['check']}] rc={row['returncode']} wall={row['wall_s']}s "
              f"peak_rss={row['peak_rss_mb']}MB")
        if row["result"]:
            print(json.dumps(row["result"], indent=2, ensure_ascii=False))
        else:
            print("STDERR:", row["stderr_tail"])
    if args.output:
        with open(args.output, "w") as f:
            json.dump({"note": "peak_rss_mb is the loading child's own ru_maxrss; "
                              "steps run in separate subprocesses",
                       "checks": rows}, f, indent=2, ensure_ascii=False)
    if any(r["returncode"] for r in rows):
        sys.exit(1)


if __name__ == "__main__":
    main()
