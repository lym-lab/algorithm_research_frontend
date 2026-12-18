"""Run Vosk conditions in separate processes, each in the same clip order."""
import csv,sys,subprocess
from pathlib import Path
from evaluate_real_aliases import DATA,read,DEMO_PASSWORD
from evaluate_asr import tokens
from bounded_alias_recovery import restore_alias
from bonus_flac import recover

def run(path,condition):
    from vosk import Model,SetLogLevel
    from evaluate_natural import transcribe
    SetLogLevel(-1)
    model=Model(str(path))
    with (DATA/"bonus"/("vosk_"+condition+".csv")).open("x",newline="",encoding="utf-8") as f:
        writer=csv.writer(f)
        writer.writerow(["id","transcript"])
        for item in read(DATA/"real_ranked/plan.json"):
            key=item["id"]
            name=key+".wav"
            if condition=="bounded":
                wav=restore_alias((DATA/"real_predictive"/name).read_bytes(),DEMO_PASSWORD)
            elif condition=="flac":
                wav=recover((DATA/"bonus/flac"/(key+".flac")).read_bytes(),DEMO_PASSWORD)
            else:
                wav=(DATA/item["cohort"]/name).read_bytes()
            writer.writerow([key," ".join(tokens(transcribe(model,wav)))])
            f.flush()

if __name__=="__main__":
    if len(sys.argv)==2:
        from concurrent.futures import ThreadPoolExecutor
        def worker(condition):
            subprocess.run([sys.executable,"-S",__file__,sys.argv[1],condition],check=True)
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(worker,["clean","repeat","bounded","flac"]))
    else:
        run(sys.argv[1],sys.argv[2])
