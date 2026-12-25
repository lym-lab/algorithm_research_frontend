"""819.2 bps engineering interpretation: four single-point writes in each selected block."""
from pathlib import Path
import sys
import numpy as np
from PIL import Image
from hashlib import sha256,shake_256

def stream(key):
    n=128**2
    seed=sha256(b"logistic/"+key.encode()).digest()
    x=(int.from_bytes(seed[:4],"big")+.5)/2**32
    mask=[]
    for j in range(128+n):
        x=3.99*x*(1-x)
        if j>=128: mask.append(x>=.5)
    dna=shake_256(b"dna/"+key.encode()).digest(n//8)
    return np.array(mask)^np.unpackbits(np.frombuffer(dna,np.uint8))
