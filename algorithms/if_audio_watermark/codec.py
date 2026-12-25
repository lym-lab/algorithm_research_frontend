"""One subprocess, one operation. An extraction job has no reference image argument."""
from pathlib import Path
import os, sys, json
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
from scipy.io import wavfile
import single_point as single
import table7_paper_residue as paper
from table7_if_layers import embed as hybrid_embed
from table8_reader import extract as hybrid_read

def layout():
    blocks=single.coordinates(882000,'F')
    return paper.Layout(blocks,blocks[:,3,3],np.arange(4096))

def run(action,method,key):
    src=Path('input.wav')
    if action=='extract':
        out=Path('restored.png')
        if method=='hybrid128':
            return hybrid_read(src,key,out)
        if method=='single64':
            single.extract(src,key,out)
        elif method=='paper128':
            paper.extract(src,key,out,'all-blocks')
        elif method=='paper64':
            _,res,_=single.decompose(paper.pcm(src),2.)
            result,_=paper.infer(res,layout())
            single.save_png(out,result['branches']^single.keystream(key))
        else:
            raise ValueError('Invalid codec')
        return method
    if action!='embed':
        raise ValueError('Invalid action')
    ref=Path('watermark.png')
    out=Path('marked.wav')
    if method=='hybrid128':
        hybrid_embed(src,ref,key,out,36.054)
    elif method=='single64':
        single.embed(src,ref,key,out)
    elif method=='paper128':
        paper.embed(src,ref,key,out,'all-blocks',36.024)
    elif method=='paper64':
        x=paper.pcm(src)
        _,res,_=single.decompose(x,2.)
        loc=layout()
        orig=res[loc.sites]
        mean=res[loc.blocks].mean(axis=(1,2))
        g=paper.calibrated_gain(x,loc,orig,mean,37.)
        zero,one=paper.candidates(orig,mean,g)
        msg=single.logo_bits(ref)^single.keystream(key)
        marked=paper.to_pcm(x[loc.sites]+(np.where(msg,one,zero)-orig))
        out.write_bytes(single.quantized_wav(44100,x,loc.sites,marked))
    else:
        raise ValueError('Invalid codec')
    return method

if __name__=='__main__':
    try:
        key=json.loads(sys.stdin.buffer.read().decode('utf-8'))
        print(run(sys.argv[1],sys.argv[2],key))
    except (ValueError,ArithmeticError,IndexError) as ex:
        print(str(ex),file=sys.stderr)
        raise SystemExit(2)
