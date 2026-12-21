import csv, hashlib, io, itertools, json, platform, wave
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import torch, numpy, scipy, yaml
from discretewm_lite.checkpoint import load_checkpoint

root=Path.cwd()
work=root/"stage7-work"
inputs=work/"inputs"
a_source=work/"member-a"
base=root/"A046_DiscreteWM_stage4/data"
rev="3acd44666656dcbb31a2a67f042bea5dbe8c8d29"
expected="df42f51be7ccbcb67aa6ea80b9ae86dae6d609f399e54bf34d9adee0649e6129"
sha=lambda b:hashlib.sha256(b).hexdigest()
rows=lambda b:list(csv.DictReader(io.StringIO(b.decode("utf-8-sig"))))
handoff=json.loads((inputs/"HANDOFF.json").read_bytes())
assert handoff["source_commit"]==rev and handoff["source_branch"]=="feature/discretewm-model-A"
w=inputs/handoff["selected_checkpoint"]
assert sha(w.read_bytes())==expected==handoff["checkpoint_sha256"][handoff["selected_checkpoint"]]
for name in ("configs/stage1_libritts_60min.yaml","configs/stage2_libritts_60min.yaml","requirements-model.txt"):
    left,right=(inputs/name).read_bytes(),(a_source/name).read_bytes()
    assert left.replace(b"\r\n",b"\n")==right.replace(b"\r\n",b"\n"), name
m,c=load_checkpoint(w,"cpu")
assert (c["format_version"],c["stage"],c["step"],c["manipulator_trained"])==(1,2,5000,True)
assert not m.training and all(p.device.type=="cpu" and torch.isfinite(p).all() for p in m.parameters())
cfg1=yaml.safe_load((inputs/"configs/stage1_libritts_60min.yaml").read_bytes())
cfg2=yaml.safe_load((inputs/"configs/stage2_libritts_60min.yaml").read_bytes())
assert c["model_config"]==cfg1["model"]==m.config.to_dict() and m.config.sample_rate==24000
train_manifest=inputs/"data/libritts_60min/manifest.csv"
manifest=rows(train_manifest.read_bytes())
source_path=base/"stage3/train-clean-100/manifest_60min.csv"
train_source={r["path"]:r for r in rows(source_path.read_bytes())}
val_archive=root/"releases/stage4/A046_LibriTTS_dev_validation.zip"
def audio_hashes(body):
    with wave.open(io.BytesIO(body)) as wav:
        assert (wav.getframerate(),wav.getnchannels(),wav.getsampwidth(),wav.getcomptype())==(24000,1,2,"NONE")
        n=wav.getnframes()
        frames=wav.readframes(n)
        assert len(frames)==n*2
    return sha(body),sha(frames),n
groups={n:[] for n in ("train","val","test")}
with ZipFile(val_archive) as z:
    assert z.testzip() is None
    val_source={r["path"]:r for r in rows(z.read("manifest.csv"))}
    val_sha={r["path"]:r for r in rows(z.read("WAV_CHECKSUMS.csv"))}
    assert len({r["path"] for r in manifest})==len(manifest)==652
    assert set(train_source)|set(val_source)=={r["path"] for r in manifest}
    for r in manifest:
        p=PurePosixPath(r["path"])
        assert p.parts==("clips",r["speaker_id"],p.name) and p.stem==r["utterance_id"]
        if r["split"]=="val":
            old=val_source[r["path"]]
            chk=val_sha[r["path"]]
            assert r["official_subset"]=="dev-clean"
            body=z.read(r["path"])
        else:
            old=chk=train_source[r["path"]]
            assert r["official_subset"]=="train-clean-100"
            assert (r["speaker_id"]=="2518")==(r["split"]=="test")
            body=(source_path.parent/r["path"]).read_bytes()
        for key in ("path","speaker_id","utterance_id","chapter_id","duration_s"):
            assert r[key]==old[key],(key,r,old)
        result=audio_hashes(body)
        assert result==(chk["wav_sha256"],chk["pcm_sha256"],int(chk["samples"]))
        groups[r["split"]].append(dict(r,wav_sha256=result[0],pcm_sha256=result[1],samples=result[2]))
assert {k:len(g) for k,g in groups.items()}==handoff["manifest_split_counts"]
testcohort=base/"stage4/matched/manifest.csv"
ref=root/"A046_DiscreteWM_stage4/docs/stage4/results/matched_trials.csv"
assert sha(testcohort.read_bytes())=="e9059a914e0d7c5fddcff6e7a3433400f49f22baa52768c5f16d8a2970572537"
assert sha(ref.read_bytes())=="5d5141b71f8590bc2db224cfe19e522cd552189f712b40b788b638b22386da9d"
official={}
for sub in ("test-clean","test-other"):
    p=base/f"stage3/{sub}/manifest.csv"
    official[sub]=rows(p.read_bytes())
    assert len(official[sub])==100
    for row in official[sub]:
        assert audio_hashes((p.parent/row["path"]).read_bytes())==(row["wav_sha256"],row["pcm_sha256"],int(row["samples"]))
for row in rows(testcohort.read_bytes()):
    assert audio_hashes((testcohort.parent/row["path"]).read_bytes())==(row["wav_sha256"],row["pcm_sha256"],int(row["samples"]))
    assert any(r["wav_sha256"]==row["wav_sha256"] and r["utterance_id"]==row["utterance_id"] for r in official[row["official_subset"]])
comp={**{f"A-{k}":v for k,v in groups.items()},**official}
overlap={}
for (x,a),(y,b) in itertools.combinations(comp.items(),2):
    keys=("speaker_id","utterance_id","wav_sha256","pcm_sha256")
    overlap[f"{x}/{y}"]={k:sorted({r[k] for r in a}&{r[k] for r in b}) for k in keys}
    assert not any(overlap[f"{x}/{y}"].values())
logs={}
for stage in (1,2):
    p=inputs/f"results/model/libritts_60min_stage{stage}"
    logs[f"stage{stage}"]=json.loads((p/"training_summary.json").read_bytes())
audit={
    "source_commit":rev, "checkpoint_sha256":expected, "checkpoint_bytes":w.stat().st_size,
    "checkpoint":{k:c[k] for k in ("format_version","stage","step","manipulator_trained","model_config")},
    "parameters":sum(p.numel() for p in m.parameters()),"state_entries":len(c["model_state"]),
    "supplier_environment":json.loads((inputs/"environment.json").read_bytes()),
    "evaluation_environment":dict(python=platform.python_version(),torch=torch.__version__,numpy=numpy.__version__,scipy=scipy.__version__,yaml=yaml.__version__),
    "handoff_manifest_sha256":sha(train_manifest.read_bytes()),
    "splits":{k:dict(clips=len(g),speakers=len({r["speaker_id"] for r in g}),seconds=sum(r["samples"] for r in g)/24000) for k,g in groups.items()},
    "frozen_comparison":dict(test_clean=100,test_other=100,cohort=12,cohort_manifest_sha256=sha(testcohort.read_bytes()),historical_trials_sha256=sha(ref.read_bytes())),
    "strict_weights_only_load":True,"overlap":overlap,"training_summaries":logs,
    "yaml_planned_steps":dict(stage1=cfg1["training"]["steps"],stage2=cfg2["training"]["steps"]),
}
(work/"input_audit.json").write_text(json.dumps(audit,indent=2,ensure_ascii=False)+"\n")
print(json.dumps({k:audit[k] for k in ("source_commit","checkpoint","splits","evaluation_environment","yaml_planned_steps")},indent=2))
