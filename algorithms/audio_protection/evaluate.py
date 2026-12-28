"""LibriSpeech test-clean 受控实验。保留全部阳性、阴性及逐窗输出以供复核。"""
import argparse
import csv
import json
import io
import tarfile
from pathlib import Path
from collections import defaultdict

import numpy as np
import soundfile as sf
from runtime import torch
import torchaudio

from watermark import RATE, BLOCK, CONDITIONS, pcm16, load_model, decode


def clips(archive):
    # 每人选择标识最小、长度至少 9 秒的语句。以文件头标识，不使用模型结果选样。
    best = {}
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            if not member.isfile() or not member.name.endswith(".flac"):
                continue
            uid = Path(member.name).stem
            spk = uid.split("-")[0]
            if spk in best and uid >= best[spk][0]:
                continue
            array, sr = sf.read(io.BytesIO(tar.extractfile(member).read()), dtype="float32")
            if sr == 16000 and array.ndim == 1 and len(array) >= 9 * sr:
                best[spk] = (uid, array[:9*sr])
    x = torch.tensor(np.stack([best[s][1] for s in sorted(best)]))
    audio = torchaudio.functional.resample(x, 16000, RATE)
    audio = pcm16(audio / audio.abs().amax(1, keepdim=True) * 0.95)
    return [best[s][0] for s in sorted(best)], audio[:, None]


def bitstring(row):
    return "".join(str(int(e)) for e in row)


def write_csv(file, rows):
    with file.open("w", encoding="utf-8-sig", newline="") as f:
        out = csv.DictWriter(f, list(rows[0]))
        out.writeheader()
        out.writerows(rows)


@torch.inference_mode()
def evaluate(ids, audio, results, device):
    wm = load_model(device)
    bits = torch.tensor(np.random.default_rng(20261218).integers(2, size=(len(ids), 16)), device=device)
    print("speakers", len(ids), "threshold", wm.threshold, "device", device, flush=True)
    details = []
    for first in range(len(ids)):
        x = audio[first:first+1].to(device)
        b = bits[first:first+1]
        n = len(x)
        marked = pcm16(wm.embed(x, b))
        base = pcm16(wm.codec.decoder(wm.codec.encoder(x))[..., :x.shape[-1]])
        def snr(ref, out):
            return (10 * torch.log10(ref.square().sum(2) /
                    (out-ref).square().sum(2).clamp_min(1e-12))).flatten().tolist()
        overall, carrier, residual = snr(x, marked), snr(x, base), snr(base, marked)
        for cond in CONDITIONS:
            # 同一重编码条件应用于正例和负例。对同一次输出比较首窗和三窗融合。
            # 与网页保持相同批次大小，避免批量核函数改变低码率下的量化边界。
            pos = wm.read(pcm16(wm.transcode(marked, cond)))
            neg = wm.read(pcm16(wm.transcode(x, cond)))
            scores, logits = (torch.cat(pair, 0) for pair in zip(pos, neg))
            for label, sl in (("w1", slice(0,1)), ("w2", slice(1,2)),
                              ("w3", slice(2,3)), ("pooled", slice(0,3))):
                score, det, pred = decode(scores[:, sl], logits[:, sl], wm.threshold)
                errors = (pred[:n] != b).sum(1)
                for j in range(n):
                    details.append(dict(utterance=ids[first+j], condition=cond, window=label,
                        message=bitstring(b[j].tolist()), decoded=bitstring(pred[j].tolist()),
                        errors=int(errors[j]), positive_score=float(score[j]),
                        negative_score=float(score[j+n]), tp=int(det[j]), fp=int(det[j+n]),
                        full=int(det[j] and errors[j]==0), snr_db=overall[j],
                        carrier_db=carrier[j], residual_db=residual[j]))
        print("processed", first+n, flush=True)
    write_csv(results/"watermark.csv", details)
    summary = []
    for cond in CONDITIONS:
        for mode in ("w1", "windows", "pooled"):
            rows = [r for r in details if r["condition"]==cond and
                    (r["window"]==mode or (mode=="windows" and r["window"]!="pooled"))]
            count = len(rows)
            r = dict(condition=cond, group=mode, n=count,
                     **{col:sum(t[col] for t in rows) for col in ("tp","fp","full","errors")})
            r.update(tpr=r["tp"]/count, fpr=r["fp"]/count,
                     fma=r["full"]/count, bit_acc=1-r["errors"]/(16*count))
            summary.append(r)
            print(cond, mode, r["tp"], r["fp"], r["full"], round(r["bit_acc"],4))
    write_csv(results/"watermark_summary.csv", summary)
    print("dB", {k: float(np.mean([r[k] for r in details]))
                 for k in ("snr_db","carrier_db","residual_db")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("test_clean", type=Path, help="OpenSLR 12 的 test-clean.tar.gz")
    parser.add_argument("--output", type=Path, default=Path("recomputed"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    uids, speech = clips(args.test_clean)
    for i in range(min(3, len(uids))):
        sf.write(args.output/(uids[i]+".wav"), speech[i, 0].numpy(), RATE, subtype="PCM_16")
    evaluate(uids, speech, args.output, torch.device(args.device))
