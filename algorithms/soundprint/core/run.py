import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from protocol import BITS, CASCADE, CODECS, score, seed_for, split_groups


def sha256(path):
    with Path(path).open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def smoke(args):
    import torch
    from backends import Timbre, load_audio, load_codec

    generator = torch.Generator().manual_seed(args.seed)
    expected = torch.randint(0, 2, (1, BITS), generator=generator).bool().to(args.device)
    timbre = Timbre(args.timbre_root, args.timbre_checkpoint, args.device)
    with torch.no_grad():
        wave = load_audio(args.audio).to(args.device)
        clean = timbre.embed(wave, expected)
        torch.testing.assert_close(timbre.decoder(clean), timbre.decode_magnitude(timbre.magnitude(clean)))
        predictions = {"clean": timbre.bits(clean)[0].tolist()}
        selected = {"clean": (), "encodec": ("encodec",), "dac": ("dac",), "both": CODECS}
        for name in selected[args.codec]:
            codec = load_codec(name, args.device, args.dac_checkpoint)
            predictions[name] = timbre.bits(codec(clean))[0].tolist()
            del codec
    bits = expected[0].tolist()
    report = dict(audio=args.audio.name, seed=args.seed, expected_bits=bits,
                  timbre_sha256=sha256(args.timbre_checkpoint),
                  conditions={name: dict(decoded_bits=predicted, **score([(bits, predicted)]))
                              for name, predicted in predictions.items()})
    if "dac" in predictions:
        report["dac_sha256"] = sha256(args.dac_checkpoint)
    write_json(args.output, report)
    print(json.dumps(report, indent=2))


def prepare_manifest(args):
    paths = sorted(path for path in args.audio.rglob("*")
                   if path.is_file() and path.suffix.lower() in (".wav", ".flac"))
    paths = paths[:args.limit]
    names = [path.relative_to(args.audio).as_posix() for path in paths]
    if args.group_dirs and any("/" not in name for name in names):
        raise ValueError("--group-dirs requires audio under speaker directories")
    groups = [name.split("/")[0] for name in names] if args.group_dirs else names
    assignment = split_groups(groups, args.seed)
    codec_names = ("encodec",) if args.codec == "encodec" else CODECS
    rows = [dict(file=f"{index}.pt", source=name, group=group, split=assignment[group])
            for index, (name, group) in enumerate(zip(names, groups))]
    manifest = dict(seed=args.seed, bits=BITS, codecs=list(codec_names), rows=rows,
                    cascade=args.cascade, timbre_sha256=sha256(args.timbre_checkpoint))
    if "dac" in codec_names:
        manifest["dac_sha256"] = sha256(args.dac_checkpoint)
    return manifest, paths


@contextmanager
def cache_writer_lock(cache):
    cache.parent.mkdir(parents=True, exist_ok=True)
    # Keep the lock file in place so all processes lock the same file.
    with (cache.parent / f".{cache.name}.lock").open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt

                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(f"Could not acquire the cache writer lock for {cache}") from error
        yield


def cache_audio_rows(args, staging, manifest, pending):
    import torch
    from backends import Timbre, load_audio, load_codec

    timbre = Timbre(args.timbre_root, args.timbre_checkpoint, args.device)
    codecs = {name: load_codec(name, args.device, args.dac_checkpoint) for name in manifest["codecs"]}
    total = len(manifest["rows"])
    for index, row in pending:
        name = row["source"]
        message = random.Random(seed_for(name, args.seed)).getrandbits(BITS)
        bits = torch.tensor([[int(bit) for bit in f"{message:0{BITS}b}"]], dtype=torch.bool,
                            device=args.device)
        with torch.no_grad():
            source = load_audio(args.audio / name).to(args.device)
            clean = timbre.embed(source, bits)
            # Verify that substituting a magnitude preserves the native decoder path.
            native = timbre.decoder(clean)
            spectral = timbre.decode_magnitude(timbre.magnitude(clean))
            torch.testing.assert_close(native, spectral)
            signals = {codec: roundtrip(clean) for codec, roundtrip in codecs.items()}
            if manifest["cascade"]:
                for condition, (first, last) in CASCADE.items():
                    signals[condition] = codecs[last](signals[first])
        cached = {codec: wave[0].cpu() for codec, wave in signals.items()}
        temporary = staging / f"{row['file']}.tmp"
        torch.save(dict(bits=bits[0].cpu(), clean=clean[0].cpu(), **cached), temporary)
        temporary.replace(staging / row["file"])
        print(f"{index + 1}/{total} {name}", flush=True)


def prepare_resumable(args, staging, manifest, paths):
    staging.mkdir(exist_ok=True)
    plan_path = staging / "plan.json"
    inventory = hashlib.sha256()
    for path in paths:
        stats = path.stat()
        inventory.update(f"{stats.st_size}:{stats.st_mtime_ns}\n".encode("ascii"))
    plan = dict(manifest=manifest, audio_root=str(args.audio.resolve()),
                timbre_root=str(args.timbre_root.resolve()), device=args.device,
                threads=args.threads, inventory_sha256=inventory.hexdigest())
    if plan_path.exists():
        if json.loads(plan_path.read_text(encoding="utf-8")) != plan:
            raise ValueError(f"Inputs differ from the frozen plan at {plan_path}")
    else:
        temporary = plan_path.with_suffix(".tmp")
        write_json(temporary, plan)
        temporary.replace(plan_path)

    pending = [(index, row) for index, row in enumerate(manifest["rows"])
               if not (staging / row["file"]).is_file()]
    batch = pending[:args.max_new_samples]
    if batch:
        cache_audio_rows(args, staging, manifest, batch)
    if len(batch) < len(pending):
        completed = len(manifest["rows"]) - len(pending) + len(batch)
        print(f"Saved {completed}/{len(manifest['rows'])} samples in {staging}; resume with the same settings.")
        return
    write_json(staging / "manifest.json", manifest)
    staging.rename(args.cache)


def prepare(args):
    with cache_writer_lock(args.cache):
        if args.cache.exists():
            raise FileExistsError(f"Cache destination already exists: {args.cache}")
        partial = args.cache.parent / f".{args.cache.name}.partial"
        if partial.exists() and not args.resume:
            raise FileExistsError(f"Partial cache exists at {partial}; use --resume")
        manifest, paths = prepare_manifest(args)
        if args.resume:
            prepare_resumable(args, partial, manifest, paths)
        else:
            with TemporaryDirectory(dir=args.cache.parent) as temporary:
                staging = Path(temporary) / "cache"
                staging.mkdir()
                cache_audio_rows(args, staging, manifest, enumerate(manifest["rows"]))
                write_json(staging / "manifest.json", manifest)
                staging.rename(args.cache)


def read_manifest(cache, *, allow_encodec_only=False):
    data = json.loads((cache / "manifest.json").read_text(encoding="utf-8"))
    if data["bits"] != BITS:
        raise ValueError("Incompatible cache protocol")
    if data["codecs"] == list(CODECS):
        return data
    if data["codecs"] == ["encodec"] and not data.get("cascade"):
        if allow_encodec_only:
            return data
        raise ValueError("An EnCodec-only cache supports evaluate --baseline; prepare with both codecs")
    raise ValueError("Incompatible cache protocol")


def samples(cache, rows, split, batch_size, shuffle):
    import torch

    class Cache(torch.utils.data.Dataset):
        files = [cache / row["file"] for row in rows if row["split"] == split]

        def __len__(self):
            return len(self.files)

        def __getitem__(self, index):
            return torch.load(self.files[index], map_location="cpu", weights_only=True)

    return torch.utils.data.DataLoader(Cache(), batch_size=batch_size, shuffle=shuffle)


def build_model(kind, preset, rate):
    from models import Restoration, Router

    if kind == "router":
        return Router(rate, len(CODECS))
    return Restoration(preset, basic_cnn=kind.startswith("cnn-"))


def load_trained(args, kind, rate):
    import torch

    path = args.models / f"{kind}.pt"
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["kind"] != kind or state["cache_sha256"] != sha256(args.cache / "manifest.json"):
        raise ValueError(f"Model {path} has a different cache or role")
    model = build_model(kind, state["preset"], rate).to(args.device).eval()
    model.load_state_dict(state["model"])
    return model


def train(args):
    import torch
    from torch.nn import functional as F
    from backends import RATE, Timbre

    torch.manual_seed(args.seed)
    manifest = read_manifest(args.cache)
    if sha256(args.timbre_checkpoint) != manifest["timbre_sha256"]:
        raise ValueError("Timbre checkpoint differs from the cache")
    router = args.kind == "router"
    timbre = None if router else Timbre(args.timbre_root, args.timbre_checkpoint, args.device)
    model = build_model(args.kind, args.preset, RATE).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    train_loader = samples(args.cache, manifest["rows"], "train", args.batch, True)
    val_loader = samples(args.cache, manifest["rows"], "val", args.batch, False)

    def losses(batch):
        if router:
            waveforms = torch.cat([batch[name] for name in CODECS]).to(args.device)
            labels = torch.arange(len(CODECS), device=args.device).repeat_interleave(len(batch["bits"]))
            yield F.cross_entropy(model(waveforms), labels)
            return
        with torch.no_grad():
            clean = timbre.magnitude(batch["clean"].to(args.device))[:, :, :-1]
        codec_names = CODECS if args.kind == "shared" else (args.kind.removeprefix("cnn-"),)
        # Backpropagate each codec's contribution before processing the next one.
        for name in codec_names:
            with torch.no_grad():
                distorted = timbre.magnitude(batch[name].to(args.device))[:, :, :-1]
            yield F.l1_loss(model(distorted), clean) / len(codec_names)

    args.models.mkdir(parents=True, exist_ok=True)
    destination = args.models / f"{args.kind}.pt"
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(train_loader, start=1):
            group_start = ((step - 1) // args.accum) * args.accum
            group_end = min(group_start + args.accum, len(train_loader))
            group_size = min(group_end * args.batch, len(train_loader.dataset)) - group_start * args.batch
            weight = len(batch["bits"]) / group_size
            for objective in losses(batch):
                if not torch.isfinite(objective):
                    raise RuntimeError(f"Non-finite training loss for {args.kind}")
                (objective * weight).backward()
            if step == group_end:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
        model.eval()
        with torch.no_grad():
            total = sum(float(objective) * len(batch["bits"]) for batch in val_loader
                        for objective in losses(batch))
        validation = total / len(val_loader.dataset)
        print(json.dumps(dict(kind=args.kind, epoch=epoch, val_loss=validation)), flush=True)
        if validation < best:
            best = validation
            with TemporaryDirectory(dir=args.models) as temporary:
                checkpoint = Path(temporary) / destination.name
                torch.save(dict(kind=args.kind, preset=args.preset, model=model.state_dict(),
                                cache_sha256=sha256(args.cache / "manifest.json"),
                                epoch=epoch, val_loss=validation), checkpoint)
                checkpoint.replace(destination)
    if best == float("inf"):
        raise RuntimeError("Training produced no valid checkpoint")


def evaluate(args):
    import torch
    from backends import RATE, Timbre

    manifest = read_manifest(args.cache, allow_encodec_only=args.baseline)
    if sha256(args.timbre_checkpoint) != manifest["timbre_sha256"]:
        raise ValueError("Timbre checkpoint differs from the cache")
    if args.cascade and not manifest.get("cascade"):
        raise ValueError("Run prepare with --cascade to include serial codec conditions")
    timbre = Timbre(args.timbre_root, args.timbre_checkpoint, args.device)
    modes = ("clean", "compressed") if args.baseline else ("clean", "compressed", "oracle", "auto")
    if args.shared:
        modes += ("shared",)
    if args.cnn:
        modes += ("cnn_auto",)
    conditions = {codec: codec for codec in manifest["codecs"]}
    if args.cascade:
        conditions.update({name: last for name, (_, last) in CASCADE.items()})
    records = {condition: {mode: [] for mode in modes} for condition in conditions}
    confusion = {condition: dict.fromkeys(CODECS, 0) for condition in conditions}
    test_rows = [row for row in manifest["rows"] if row["split"] == "test"]
    details = []
    model_hashes = {}
    models = {}
    if not args.baseline:
        kinds = [*CODECS, "router"]
        if args.shared:
            kinds.append("shared")
        if args.cnn:
            kinds.extend(f"cnn-{codec}" for codec in CODECS)
        for kind in kinds:
            models[kind] = load_trained(args, kind, RATE)
            model_hashes[kind] = sha256(args.models / f"{kind}.pt")

    if args.case_dir:
        from cases import save_case
        args.case_dir.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for index, batch in enumerate(samples(args.cache, manifest["rows"], "test", 1, False)):
            expected = batch["bits"][0].tolist()
            clean = timbre.bits(batch["clean"].to(args.device))[0].tolist()
            for condition, codec in conditions.items():
                wave = batch[condition].to(args.device)
                outputs = dict(clean=clean, compressed=timbre.bits(wave)[0].tolist())
                if not args.baseline:
                    predicted = CODECS[int(models["router"](wave).argmax(dim=1).item())]
                    confusion[condition][predicted] += 1
                    outputs["oracle"] = timbre.restore_bits(wave, models[codec])[0].tolist()
                    outputs["auto"] = (outputs["oracle"] if predicted == codec else
                                       timbre.restore_bits(wave, models[predicted])[0].tolist())
                    if args.shared:
                        outputs["shared"] = timbre.restore_bits(wave, models["shared"])[0].tolist()
                    if args.cnn:
                        outputs["cnn_auto"] = timbre.restore_bits(wave, models[f"cnn-{predicted}"])[0].tolist()
                    if args.case_dir and index == 0:
                        distorted = timbre.magnitude(wave)
                        restored = timbre.restore_magnitude(distorted, models[predicted])
                        reference = timbre.magnitude(batch["clean"].to(args.device))
                        save_case(args.case_dir, condition, predicted, test_rows[index]["source"], expected,
                                  outputs, (reference, distorted, restored))
                for mode, bits in outputs.items():
                    records[condition][mode].append((expected, bits))
                if args.details:
                    details.append(dict(source=test_rows[index]["source"], condition=condition,
                                        expected_bits=expected, decoded_bits=outputs,
                                        selected_expert=None if args.baseline else predicted))
    report = dict(split="test", bit_count=BITS, cache_sha256=sha256(args.cache / "manifest.json"),
                  timbre_sha256=manifest["timbre_sha256"])
    if "dac" in manifest["codecs"]:
        report["dac_sha256"] = manifest["dac_sha256"]
    report["metrics"] = {name: {mode: score(rows) for mode, rows in results.items()}
                         for name, results in records.items()}
    if not args.baseline:
        total = sum(sum(confusion[codec].values()) for codec in CODECS)
        report.update(model_sha256=model_hashes,
                      router_confusion={codec: confusion[codec] for codec in CODECS},
                      router_accuracy=sum(confusion[codec][codec] for codec in CODECS) / total)
        if args.cascade:
            report["cascade_router_predictions"] = {name: confusion[name] for name in CASCADE}
            report["cascade_oracle_expert"] = {name: conditions[name] for name in CASCADE}
    write_json(args.output, report)
    if args.details:
        write_json(args.details, dict(cache_sha256=report["cache_sha256"], samples=details))
    print(json.dumps(report, indent=2))


def detect(args):
    import torch
    from backends import RATE, Timbre, load_audio

    manifest = read_manifest(args.cache)
    if sha256(args.timbre_checkpoint) != manifest["timbre_sha256"]:
        raise ValueError("Timbre checkpoint differs from the cache")
    timbre = Timbre(args.timbre_root, args.timbre_checkpoint, args.device)
    wave = load_audio(args.audio).to(args.device)
    router = load_trained(args, "router", RATE)
    with torch.no_grad():
        probabilities = router(wave).softmax(dim=1)[0]
        codec = CODECS[int(probabilities.argmax().item())]
        expert = load_trained(args, codec, RATE)
        compressed = timbre.bits(wave)[0].int().tolist()
        restored = timbre.restore_bits(wave, expert)[0].int().tolist()
    print(json.dumps(dict(codec=codec, probabilities=dict(zip(CODECS, probabilities.tolist())),
                          compressed_bits=compressed, restored_bits=restored), indent=2))


def positive(value):
    integer = int(value)
    if integer < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return integer


def main():
    parser = argparse.ArgumentParser(description="Timbre codec restoration reproduction")
    commands = parser.add_subparsers(required=True)
    backend = argparse.ArgumentParser(add_help=False)
    backend.add_argument("--timbre-root", type=Path, required=True)
    backend.add_argument("--timbre-checkpoint", type=Path, required=True)
    backend.add_argument("--device", default="cpu")
    backend.add_argument("--threads", type=positive)
    shared = argparse.ArgumentParser(add_help=False, parents=[backend])
    shared.add_argument("--cache", type=Path, required=True)

    single = commands.add_parser("smoke", parents=[backend])
    single.add_argument("--audio", type=Path, required=True)
    single.add_argument("--dac-checkpoint", type=Path)
    single.add_argument("--codec", choices=("clean", *CODECS, "both"), default="both")
    single.add_argument("--output", type=Path, required=True)
    single.add_argument("--seed", type=int, default=2026)
    single.set_defaults(run=smoke)

    prep = commands.add_parser("prepare", parents=[shared])
    prep.add_argument("--audio", type=Path, required=True)
    prep.add_argument("--codec", choices=("encodec", "both"), default="both")
    prep.add_argument("--dac-checkpoint", type=Path)
    prep.add_argument("--limit", type=positive)
    prep.add_argument("--resume", action="store_true")
    prep.add_argument("--max-new-samples", type=int, metavar="N")
    prep.add_argument("--group-dirs", action="store_true")
    prep.add_argument("--cascade", action="store_true")
    prep.add_argument("--seed", type=int, default=2026)
    prep.set_defaults(run=prepare)

    fit = commands.add_parser("train", parents=[shared])
    fit.add_argument("--kind", choices=(*CODECS, "router", "shared", *(f"cnn-{codec}" for codec in CODECS)),
                     required=True)
    fit.add_argument("--models", type=Path, required=True)
    fit.add_argument("--preset", choices=("compact", "nine-level"), default="compact")
    fit.add_argument("--epochs", type=positive, default=1)
    fit.add_argument("--batch", type=positive, default=1)
    fit.add_argument("--accum", type=positive, default=1)
    fit.add_argument("--lr", type=float, default=1e-4)
    fit.add_argument("--seed", type=int, default=2026)
    fit.set_defaults(run=train)

    test = commands.add_parser("evaluate", parents=[shared])
    test.add_argument("--models", type=Path)
    test.add_argument("--baseline", action="store_true")
    test.add_argument("--shared", action="store_true")
    test.add_argument("--cnn", action="store_true")
    test.add_argument("--cascade", action="store_true")
    test.add_argument("--case-dir", type=Path)
    test.add_argument("--details", type=Path)
    test.add_argument("--output", type=Path, required=True)
    test.set_defaults(run=evaluate)

    inference = commands.add_parser("detect", parents=[shared])
    inference.add_argument("--models", type=Path, required=True)
    inference.add_argument("--audio", type=Path, required=True)
    inference.set_defaults(run=detect)
    args = parser.parse_args()
    if args.run is smoke and args.codec in ("both", "dac") and args.dac_checkpoint is None:
        parser.error("smoke with DAC requires --dac-checkpoint")
    if args.run is prepare:
        if args.codec == "both" and args.dac_checkpoint is None:
            parser.error("prepare with both codecs requires --dac-checkpoint")
        if args.cascade and args.codec != "both":
            parser.error("prepare --cascade requires both codecs")
        if args.max_new_samples is not None and (not args.resume or args.max_new_samples < 0):
            parser.error("prepare --max-new-samples requires --resume and a nonnegative value")
    if args.run is evaluate and not args.baseline and args.models is None:
        parser.error("evaluate requires --models unless --baseline is set")
    if args.run is evaluate and args.baseline and (args.shared or args.cnn or args.case_dir):
        parser.error("--shared, --cnn and --case-dir require trained model evaluation")
    if args.run is evaluate and args.details and args.details.resolve() == args.output.resolve():
        parser.error("--details and --output must use different files")
    if args.threads and not (args.run is prepare and args.max_new_samples == 0):
        import torch
        torch.set_num_threads(args.threads)
    args.run(args)


if __name__ == "__main__":
    main()
