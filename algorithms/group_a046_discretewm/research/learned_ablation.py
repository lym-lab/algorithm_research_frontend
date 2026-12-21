"""Isolate the learned study's explicit parity carrier on the same held-out WAVs."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import random
import tempfile

import numpy as np
import torch

from experiments.run import stable_seed
from watermark.baseline import _read_wav, _write_wav
from .learned_discrete import TinySpectralVQ, wav_clips, decode_file, mask_positions, BITS, FRAMES, save_csv


@torch.no_grad()
def run(model, clips, out):
    no_carrier = copy.deepcopy(model)
    no_carrier.carrier_template.zero_()
    rows=[]
    with tempfile.TemporaryDirectory() as temporary:
        wav=Path(temporary)/"test.wav"
        for audio, entry in clips:
            for trial in range(3):
                seed=stable_seed(442,entry["sample"],trial)
                pos=torch.tensor([mask_positions(FRAMES,seed)])
                bits=torch.tensor([random.Random(seed).choices((0,1),k=BITS)])
                expected="".join(map(str,bits[0].tolist()))
                for mode,engine in (("trained_carrier",model),("zero_carrier",no_carrier)):
                    marked=engine.synthesize(audio[None],pos,bits,"nearest")[0][0].numpy()
                    _write_wav(wav,marked)
                    prediction,_=decode_file(model,wav,seed)
                    errors=sum(a!=b for a,b in zip(prediction,expected))
                    source=audio.numpy()
                    error=np.sum((source-_read_wav(wav))**2)
                    row=dict(entry,trial=trial,seed=seed,mode=mode,expected=expected,decoded=prediction,
                             errors=errors,ber=errors/BITS,complete=int(errors==0),
                             snr_db=float(10*np.log10((np.sum(source**2)+1e-20)/(error+1e-20))))
                    rows.append(row)
                    if mode=="zero_carrier" and errors and not (out/"example_carrier_ablation_failure.wav").exists():
                        _write_wav(out/"example_carrier_ablation_failure.wav",_read_wav(wav))
                        (out/"example_carrier_ablation_failure.json").write_text(json.dumps(row,indent=2)+"\n")
    save_csv(out/"carrier_ablation.csv",rows)
    print(f"{len(rows)} independent matched rereads.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--test",type=Path,nargs=2,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(2)
    model=TinySpectralVQ()
    model.load_state_dict(torch.load(a.checkpoint,map_location="cpu",weights_only=True)["state_dict"])
    model.eval()
    run(model,wav_clips(a.test,"test",1,442),a.out)

if __name__=="__main__":
    main()
