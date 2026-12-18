"""Measure the single-file size, fidelity and metadata survival tradeoff."""
import csv,sys
from pathlib import Path
from hashlib import sha256
from bonus_flac import pack,recover,playable,APP
from evaluate_author_samples import wav2vec
from evaluate_asr import tokens,word_edits
from evaluate_real_aliases import DATA,read,DEMO_PASSWORD
from spoken_alias import unpack

def rejected(blob):
    try:
        recover(blob,DEMO_PASSWORD)
    except ValueError:
        return True
    return False

def run(weights):
    recognize=wav2vec(weights,DATA/"author_samples/vocab.json")
    out=DATA/"bonus"
    folder=out/"flac"
    folder.mkdir(exist_ok=True)
    with (out/"transport.csv").open("x",newline="",encoding="utf-8") as f:
        for i,item in enumerate(read(DATA/"real_ranked/plan.json")):
            key=item["id"]
            name=key+".wav"
            original=(DATA/item["cohort"]/name).read_bytes()
            exact=(DATA/"real_results"/name).read_bytes()
            public,patch=unpack(exact)
            blob=pack(exact)
            path=folder/(key+".flac")
            path.write_bytes(blob)
            blob=path.read_bytes()
            decoded=recover(blob,DEMO_PASSWORD)
            assert decoded==original and playable(blob)==public
            # Remove the complete APPLICATION block, marking STREAMINFO as last.
            assert blob[42]==130 and blob[46:50]==APP
            stripped=blob[:4]+bytes([128])+blob[5:42]+blob[46+int.from_bytes(blob[43:46],"big"):]
            assert playable(stripped)==public and rejected(stripped)
            tampered=bytearray(blob)
            tampered[50+len(patch)-1]^=1
            assert rejected(bytes(tampered))
            hyp=tokens(recognize(decoded))
            ref=tokens(item["context"].replace("[MASK]",item["keyword"]))
            row=dict(id=key,public=len(public),riff=len(exact),flac=len(blob),stripped=len(stripped),
                     patch=len(patch),original_sha=sha256(decoded).hexdigest(),flac_sha=sha256(blob).hexdigest(),
                     transcript=" ".join(hyp),errors=word_edits(ref,hyp),stripped_rejected=True,tamper_rejected=True)
            if not i:
                writer=csv.DictWriter(f,fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            print(key,flush=True)
if __name__=="__main__":
    run(Path(sys.argv[1]))
