"""Generate the original course example using a synthetic signal and numeric test pattern."""
from pathlib import Path
from api import experiment, RATE
import numpy as np
import soundfile as sf
from PIL import Image

folder = Path(__file__).resolve().parents[2] / "public/samples/group_n025_sstd"
t = np.arange(3 * RATE) / RATE
x = 0.18 * np.sin(2*np.pi*(220*t+35*t*t)) + 0.06*np.sin(2*np.pi*660*t)
x *= np.sin(np.pi*t/3)**2
sf.write(folder / 'input.wav', x, RATE, subtype='PCM_16')
y, x = np.indices((64,64))
pattern = ((x//8 + y//8) % 2 * 128 + x + y).astype(np.uint8)
Image.fromarray(pattern).save(folder / 'watermark.png')
files = experiment((folder/'input.wav').read_bytes(), (folder/'watermark.png').read_bytes(),
                   {"alpha":0.25, "gain":0.8})
for name, (_, content) in files.items():
    (folder/name).write_bytes(content)
print(files["metrics.json"][1].decode())
