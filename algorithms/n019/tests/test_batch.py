import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest


@pytest.mark.skipif(not os.getenv("N019_DU_ASSETS"), reason="needs the eight-scene weights")
def test_batch_eight(tmp_path, monkeypatch):
    import soundfile as sf
    import torch
    from n019.units import HubertFrameExtractor, KMeansCodebook
    from n019.audio import load_audio_16k
    from n019.anonymize import main

    samples = Path(__file__).resolve().parents[3]/'public/samples/n019'
    manifest = json.loads((samples/'studio.json').read_text())
    du = Path(os.environ["N019_DU_ASSETS"])
    banks = {"nt":os.environ["N019_TARGET_BANK"], "ecapa":str(du/"ecapa_target_bank.npz")}
    duration = {"nt":"nt_duration.pt","ecapa":"ecapa_duration.pt","pred":"pred_duration.pt"}
    device = torch.device("cpu")
    encoder = HubertFrameExtractor(Path(os.environ["N019_HUBERT_MODEL"]), device, layer=6)
    frames, _ = encoder.extract([load_audio_16k(samples/"input.wav")])
    codes = KMeansCodebook.load(Path(os.environ["N019_CODEBOOK"])).assign(frames[0], device=device)
    np.save(tmp_path/"units.npy", codes.cpu().numpy())
    def record(name, row):
        path = tmp_path/name
        path.write_text(json.dumps(row)+"\n")
        return str(path)
    source = record("source.jsonl",dict(id="demo",speaker="5703"))
    units = record("units.jsonl",dict(id="demo",codes_path=str(tmp_path/"units.npy")))
    rows = [r for r in manifest["outputs"] if r["seed"] == 42]
    assert len(rows) == 8
    for row in rows:
        scenario = row["scenario"]
        _, rhythm, voice = scenario.split("-")
        out = tmp_path/scenario
        targets = record("map.jsonl",dict(source_id="demo",source_speaker="5703",target_speaker=row["target_speaker"]))
        args = ["n019.anonymize","--device","cpu","--source-manifest",source,"--unit-records",units,
                "--target-map",targets,"--vocoder-type",voice,"--vocoder",str(du/f"{voice}_vocoder.pt"),
                "--vocoder-embeddings",banks[voice],"--duration-mode",rhythm,"--out-dir",str(out)]
        if rhythm != "orig":
            args += ["--duration-model",str(du/duration[rhythm])]
        if rhythm in banks:
            args += ["--duration-embeddings",banks[rhythm]]
        monkeypatch.setattr(sys,"argv",args)
        main()
        actual, sr = sf.read(json.loads((out/"anon.jsonl").read_text())["audio"], dtype="int16")
        expected, ref_sr = sf.read(samples/f"{scenario}-42.wav",dtype="int16")
        assert sr == ref_sr == 16000 and actual.shape == expected.shape
        assert np.mean((actual.astype(float)-expected)**2) < .25, scenario
