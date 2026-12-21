"""CPU-scale learned spectral VQ watermark study. Independent of Member A's model."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import random
import tempfile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.run import load_clips, get_segment, stable_seed
from quality import WidebandPESQ
from watermark.baseline import _read_wav, _write_wav

FFT, HOP, FRAMES = 400, 80, 193
SAMPLES, WIDTH, BINS, BOOK, BITS = (FRAMES - 1) * HOP, 16, 201, 32, 8


def spec(audio):
    window = torch.hann_window(FFT, device=audio.device)
    return torch.stft(audio, FFT, HOP, FFT, window, return_complex=True)


def waveform(transformed, count):
    window = torch.hann_window(FFT, device=transformed.device)
    return torch.istft(transformed, FFT, HOP, FFT, window, length=count)


def mask_positions(frames, seed):
    return sorted(random.Random(seed).sample(range(7, frames - 7, 7), BITS))


class TinySpectralVQ(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv1d(BINS, 32, 3, padding=1), nn.GELU(),
                                     nn.Conv1d(32, WIDTH, 3, padding=1))
        self.book = nn.Embedding(BOOK, WIDTH)
        self.decoder = nn.Sequential(nn.Conv1d(BINS + WIDTH + 1, 40, 3, padding=1), nn.GELU(),
                                     nn.Conv1d(40, BINS, 3, padding=1))
        self.reader = nn.Sequential(nn.Conv1d(BINS, 48, 5, padding=2), nn.GELU(),
                                    nn.Conv1d(48, 32, 3, padding=1), nn.GELU(),
                                    nn.Conv1d(32, 2, 1))
        self.context = nn.Sequential(nn.Conv1d(WIDTH + 1, 40, 5, padding=2), nn.GELU(),
                                     nn.Conv1d(40, 40, 5, padding=2), nn.GELU(),
                                     nn.Conv1d(40, BOOK, 1))
        template = torch.zeros(BINS)
        template[38:158] = torch.tensor([1.0, 1.0, -1.0, -1.0]).repeat(30)
        self.carrier_template = nn.Parameter(template * .35)
        self.register_buffer("spread", torch.tensor([.5, 1., .5]).view(1, 1, 3))

    def distances(self, encoded):
        centers = self.book.weight
        return (encoded.square().sum(-1, keepdim=True)
                - 2 * encoded @ centers.T + centers.square().sum(-1))

    @torch.no_grad()
    def initialize_book(self, audio):
        encoded = self.encoder(torch.log1p(spec(audio).abs())).transpose(1, 2).reshape(-1, WIDTH)
        choice = torch.randperm(len(encoded), device=encoded.device)[:BOOK]
        self.book.weight.copy_(encoded[choice])

    def original(self, audio):
        transform = spec(audio)
        magnitude = transform.abs()
        encoded = self.encoder(torch.log1p(magnitude)).transpose(1, 2)
        return transform, magnitude, encoded, self.distances(encoded)

    def predict_context(self, ids, mask):
        vectors = self.book(ids).transpose(1, 2) * (1 - mask)
        return self.context(torch.cat((vectors, mask), 1)).transpose(1, 2)

    def synthesize(self, audio, slots, bits, choice="nearest"):
        transform, magnitude, encoded, distances = self.original(audio)
        ids = distances.argmin(-1)
        batch = torch.arange(len(audio), device=audio.device)[:, None]
        mask = torch.zeros_like(magnitude[:, :1])
        mask[batch, 0, slots] = 1
        parity = torch.arange(BOOK, device=audio.device) % 2
        allowed = parity[None,None,:] == bits[:,:,None]
        if choice == "predictor":
            scores = self.predict_context(ids, mask)[batch, slots]
        else:
            scores = -distances[batch, slots]
        replacement = scores.masked_fill(~allowed, -torch.inf).argmax(-1)
        marked_ids = ids.clone()
        marked_ids[batch, slots] = torch.where(ids[batch, slots] % 2 == bits, ids[batch, slots], replacement)

        book_original = self.book(ids)
        book_marked = self.book(marked_ids)
        straight = encoded + (book_marked - encoded).detach()
        softened = F.conv1d(mask, self.spread, padding=1).clamp(0, 1)
        context = torch.log1p(magnitude) * (1-softened)
        decoder_guess = F.softplus(self.decoder(torch.cat((context, straight.transpose(1, 2), softened), 1)))
        mixed = (1 - softened * .12) * magnitude + softened * .12 * decoder_guess

        # This constrained, trainable residual reads parity only from the discrete IDs.
        # The original phase and unmasked magnitude remain available to the synthesis path.
        signs = torch.zeros_like(mask)
        signs[batch, 0, slots] = (2 * (marked_ids[batch, slots] % 2) - 1).float()
        shaped = F.conv1d(signs, self.spread, padding=1)
        marked_mag = mixed + (magnitude + .08) * shaped * self.carrier_template.tanh()[None,:,None]
        phase = torch.polar(torch.ones_like(magnitude), transform.angle())
        marked = waveform(phase * marked_mag.clamp_min(0), audio.shape[-1])
        code_loss = F.mse_loss(book_original, encoded.detach()) + .25*F.mse_loss(encoded, book_original.detach())
        soft_usage = (-distances*30).softmax(-1).mean((0,1))
        competition = (soft_usage * (soft_usage.clamp_min(1e-8).log() + np.log(BOOK))).sum()
        return marked, ids, marked_ids, mask, code_loss, competition

    def read(self, audio):
        return self.reader(torch.log1p(spec(audio).abs()))


def wav_clips(manifests, split, quota, seed):
    originals = load_clips(manifests, split=split, per_speaker=quota)
    output = []
    for path, row in originals:
        signal = _read_wav(path)
        if len(signal) < SAMPLES:
            raise ValueError(f"Research crop too short: {path}")
        position = stable_seed(seed, row["sample"])
        segment, offset = get_segment(signal, SAMPLES/24000, position)
        output.append((torch.from_numpy(segment.astype(np.float32)), dict(row, crop_start_sample=offset)))
    return output


def indexed_payload(batch, root, device):
    slots = [mask_positions(FRAMES, stable_seed(root, "position", k)) for k in range(batch)]
    bits = [random.Random(stable_seed(root,"bits",k)).choices((0,1), k=BITS) for k in range(batch)]
    return torch.tensor(slots, device=device), torch.tensor(bits, device=device)


def noisify(audio, rng, snr=None):
    hard = (audio * 32768).round().clamp(-32768,32767) / 32768
    audio = audio + (hard - audio).detach()
    if snr is None:
        return audio
    noise = torch.randn(audio.shape, generator=rng, device=audio.device)
    factor = audio.square().mean(-1, keepdim=True).sqrt() / noise.square().mean(-1, keepdim=True).sqrt().clamp_min(1e-8)
    return audio + noise * factor * 10 ** (-snr/20)


def train(model, clips, validation, args, out):
    device = next(model.parameters()).device
    bank = torch.stack([audio for audio,_ in clips]).to(device)
    validation_bank = torch.stack([audio for audio,_ in validation]).to(device)
    rng = torch.Generator(device=device).manual_seed(args.seed)
    model.initialize_book(bank[:6])
    common = [p for name,p in model.named_parameters() if not name.startswith("context.")]
    optimizer = torch.optim.AdamW(common, lr=.0015)
    predictor = torch.optim.AdamW(model.context.parameters(), lr=.002)
    logs = []
    count = args.warmup + args.joint + args.context_steps
    for step in range(count):
        part = "overfit" if step < args.warmup else ("joint" if step < args.warmup + args.joint else "context")
        n = min(4,len(bank)) if part == "overfit" else len(bank)
        source = bank[torch.randint(n,(4,),generator=rng,device=device)]
        slots,bits = indexed_payload(len(source), args.seed+step, device)
        rows = torch.arange(len(source),device=device)[:,None]
        if part == "context":
            predictor.zero_grad(set_to_none=True)
            with torch.no_grad():
                ids = model.original(source)[3].argmin(-1)
            masked = torch.zeros((len(source),1,FRAMES),device=device)
            masked[rows,0,slots] = 1
            logits = model.predict_context(ids, masked)
            targets = ids[rows,slots]
            loss = F.cross_entropy(logits[rows,slots].reshape(-1,BOOK), targets.reshape(-1))
            loss.backward()
            norm = float(torch.nn.utils.clip_grad_norm_(model.context.parameters(), 2.))
            predictor.step()
            record = {"joint_loss":float(loss.detach()),"context_accuracy":float((logits[rows,slots].argmax(-1)==targets).float().mean())}
        else:
            optimizer.zero_grad(set_to_none=True)
            marked,ids,marked_ids,mask,quant,usage = model.synthesize(source, slots, bits)
            noisy_snr = None if part == "overfit" or step % 4 == 0 else 20+(step % 16)
            predicted = model.read(noisify(marked,rng,noisy_snr))
            parity = F.binary_cross_entropy_with_logits(predicted[rows,0,slots], bits.float())
            locator = F.binary_cross_entropy_with_logits(predicted[:,1:2],mask,pos_weight=torch.tensor(8.,device=device))
            wave_loss = (marked-source).abs().mean()
            spectral_loss = (torch.log1p(spec(marked).abs())-torch.log1p(spec(source).abs())).abs().mean()
            loss = 5*wave_loss + spectral_loss + .3*quant + .05*usage + parity + .15*locator
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite training loss at {step}")
            loss.backward()
            norm = float(torch.nn.utils.clip_grad_norm_(common, 3.))
            optimizer.step()
            record = {"joint_loss":float(loss.detach()),"parity_loss":float(parity.detach()),
                      "localizer_loss":float(locator.detach()),"wave_l1":float(wave_loss.detach()),
                      "spectral_l1":float(spectral_loss.detach()),"vq_loss":float(quant.detach()),
                      "train_ber":float(((predicted[rows,0,slots]>=0)!=bits).float().mean()), "training_snr":noisy_snr}
        record.update(step=step,phase=part,codewords_used=len(ids.unique()), gradient_l2_before_clip=norm)
        if step % 20 == 0 or step in (args.warmup-1,args.warmup+args.joint-1,count-1):
            with torch.no_grad():
                positions, target = indexed_payload(len(validation_bank), args.seed+10000, device)
                validation_rows = torch.arange(len(validation_bank),device=device)[:,None]
                signed, vid, _, _, _, _ = model.synthesize(validation_bank,positions,target,
                                                           "predictor" if part=="context" else "nearest")
                infer = model.read(noisify(signed,rng,25))
                record.update(validation_25db_ber=float(((infer[validation_rows,0,positions]>=0)!=target).float().mean()),
                              validation_codewords=len(vid.unique()))
            print(json.dumps(record), flush=True)
        logs.append(record)
        if step in (args.warmup-1,args.warmup+args.joint-1,count-1):
            torch.save({"state_dict":model.state_dict(),"seed":args.seed,"phase":part,"step":step},
                       out / f"checkpoint_{part}.pt")
            save_csv(out/"training.csv",logs)


def save_csv(path, rows):
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(key for r in rows for key in r)))
        writer.writeheader()
        writer.writerows(rows)


@torch.no_grad()
def decode_file(model, wav, seed):
    pcm = torch.from_numpy(_read_wav(wav).astype(np.float32))[None]
    predicted = model.read(pcm)[0]
    positions = mask_positions(predicted.shape[-1],seed)
    bits = "".join(str(int(x)) for x in (predicted[0, positions]>=0).tolist())
    return bits, predicted


@torch.no_grad()
def evaluate(model, cohorts, args, out):
    model.eval()
    rng = np.random.default_rng(args.seed)
    quality = WidebandPESQ(True)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        temporary = Path(tmp)/"actual.wav"
        for name, clips in cohorts.items():
            for signal, row in clips:
                ref = signal.numpy().astype(np.float64)
                for trial in range(3):
                    key=stable_seed(args.seed,row["sample"],trial)
                    positions = torch.tensor([mask_positions(FRAMES,key)])
                    bits = torch.tensor([random.Random(key).choices((0,1),k=BITS)])
                    expected = "".join(map(str,bits[0].tolist()))
                    for method in ("nearest","predictor"):
                        reconstructed, original_ids, marked_ids, _, _, _ = model.synthesize(signal[None],positions,bits,method)
                        direct = "".join(map(str,(marked_ids[0,positions[0]]%2).tolist()))
                        marked = reconstructed[0].numpy().astype(np.float64)
                        _write_wav(temporary,marked)
                        clean = _read_wav(temporary)
                        snr_db = float(10*np.log10(max(np.sum(ref**2),1e-18)/max(np.sum((ref-clean)**2),1e-18)))
                        pq_status,pq,_ = quality.compare(ref,clean)
                        for condition in ("clean","gaussian20"):
                            if condition=="gaussian20":
                                attack_rng=np.random.default_rng(stable_seed(key,"evaluation_noise"))
                                noise=attack_rng.standard_normal(len(clean))
                                scale=.1*np.sqrt(np.mean(clean**2))/max(1e-10,np.sqrt(np.mean(noise**2)))
                                _write_wav(temporary,clean+noise*scale)
                            recovered, predictions = decode_file(model,temporary,key)
                            top=predictions[1].topk(BITS).indices.sort().values
                            located = "".join(str(int(x)) for x in (predictions[0,top]>=0).tolist())
                            localizer_overlap=len(set(top.tolist()) & set(positions[0].tolist()))/BITS
                            errors=sum(a!=b for a,b in zip(expected,recovered))
                            rows.append(dict(row,cohort=name,trial=trial,method=method,condition=condition,
                                             seed=key,expected=expected,token=direct,recovered=recovered,ber=errors/BITS,
                                             complete=int(errors==0),located_candidate=located,
                                             exact_locator_overlap=localizer_overlap,codewords=len(original_ids.unique()),
                                             snr_db=snr_db if condition=="clean" else None,
                                             pesq=pq if condition=="clean" else None,pesq_status=pq_status if condition=="clean" else None))
                            if name=="heldout" and trial==0 and condition=="clean" and method=="nearest":
                                example=out/("example_success" if errors==0 else "example_failure")
                                if not example.with_suffix(".json").exists():
                                    _write_wav(example.with_suffix(".wav"), clean)
                                    example.with_suffix(".json").write_text(json.dumps(rows[-1],indent=2)+"\n")
    save_csv(out/"wav_validation.csv",rows)
    print(f"Completed {len(rows)} actual PCM16 WAV rewrites and reads.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train",type=Path)
    p.add_argument("--val",type=Path)
    p.add_argument("--test",type=Path,nargs=2)
    p.add_argument("--out",type=Path)
    p.add_argument("--warmup",type=int,default=80)
    p.add_argument("--joint",type=int,default=340)
    p.add_argument("--context-steps",type=int,default=120)
    p.add_argument("--seed",type=int,default=442)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--decode",type=Path)
    args=p.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    model=TinySpectralVQ()
    if args.decode:
        model.load_state_dict(torch.load(args.checkpoint,map_location="cpu",weights_only=True)["state_dict"])
        model.eval()
        print(decode_file(model,args.decode,args.seed)[0])
        return
    if not (args.train and args.val and args.test and args.out and min(args.warmup,args.joint,args.context_steps)>0):
        p.error("Training/validation/held-out manifests, output path and positive step counts are required.")
    args.out.mkdir(parents=True,exist_ok=True)
    training = wav_clips([args.train],"train",3,args.seed)
    validation = wav_clips([args.val],"val",6,args.seed)
    heldout = wav_clips(args.test,"test",1,args.seed)
    speakers = [{row["speaker_id"] for _,row in part} for part in (training,validation,heldout)]
    if any(speakers[i]&speakers[j] for i,j in ((0,1),(0,2),(1,2))):
        raise ValueError("Overlapping speakers")
    meta={"torch":str(torch.__version__),"seed":args.seed,"train":len(training),"validation":len(validation),
          "heldout":len(heldout),"speakers":[sorted(x) for x in speakers],"fft":FFT,"hop":HOP,
          "samples":SAMPLES,"book":BOOK,"dimension":WIDTH,"bits":BITS,
          "steps":[args.warmup,args.joint,args.context_steps],"device":"cpu"}
    (args.out/"run.json").write_text(json.dumps(meta,indent=2)+"\n")
    train(model,training,validation,args,args.out)
    evaluate(model,{"overfit":training[:4],"dev":validation,"heldout":heldout},args,args.out)

if __name__=="__main__":
    main()
