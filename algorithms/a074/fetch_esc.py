from pathlib import Path
import csv, time, soundfile as sf, io
from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlopen
DIR=Path("data/esc")
BASE="https://raw.githubusercontent.com/karoldvl/ESC-50/master/"
CATS="car_horn keyboard_typing laughing siren water_drops rain".split()
def fetch(row):
    path=DIR/row["category"]/row["filename"]
    path.parent.mkdir(exist_ok=True)
    if path.exists():return
    for i in range(4):
        try:
            with urlopen(BASE+"audio/"+path.name,timeout=25) as f: content=f.read()
            info=sf.info(io.BytesIO(content))
            assert info.frames==220500 and info.samplerate==44100
            path.write_bytes(content)
            return
        except Exception as e:
            if i==3: print(path,e,flush=True)
            time.sleep(i+1)
if __name__=="__main__":
    DIR.mkdir(parents=True,exist_ok=True)
    if not (DIR/"esc50.csv").exists():
        (DIR/"esc50.csv").write_bytes(urlopen(BASE+"meta/esc50.csv").read())
    with (DIR/"esc50.csv").open() as f:
        rows=[r for r in csv.DictReader(f) if r["category"] in CATS]
    with ThreadPoolExecutor(10) as pool: list(pool.map(fetch,rows))
    print({c:len(list((DIR/c).glob("*.wav"))) for c in CATS})
