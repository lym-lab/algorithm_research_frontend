import argparse
from pathlib import Path

from . import VPC_DATASETS


def subcommand(commands, name, help_text, module, function):
    parser = commands.add_parser(name, help=help_text)
    parser.set_defaults(action=(module, function))
    return parser


def device(parser):
    parser.add_argument("--device", default="cpu", help="cpu, cuda or cuda:N")


def inference_options(parser):
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--pool", type=Path)
    parser.add_argument("--identity", choices=("anon", "original", "zero"), default="anon")
    parser.add_argument("--quantizers", choices=("all", "first", "residual"), default="all")
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--pool-size", type=int, default=10)
    parser.add_argument("--gaussian-std", type=float, default=1.0)
    pool_noise = parser.add_mutually_exclusive_group()
    pool_noise.add_argument("--gaussian-from-pool", action="store_true",
                            help="Match the Gaussian mean and per-channel scale to eligible pool speakers")
    pool_noise.add_argument("--gaussian-pool-covariance", action="store_true",
                            help="Sample correlated noise from eligible speaker vectors. Set its scale with --gaussian-std.")
    parser.add_argument("--residual-calibration", type=Path,
                        help="Optional training-set NPZ for residual mean and scale correction (HMS)")
    parser.add_argument("--chunk-samples", type=int,
                        help="Encode overlapping windows, e.g. 10240 for the training window. Default: whole utterance.")
    parser.add_argument("--rvq-beam-width", type=int, default=1,
                        help="Search residual RVQ codes with this beam width, keeping the first code fixed")
    device(parser)


def main():
    parser = argparse.ArgumentParser(description="Independent EASY reproduction for VoicePrivacy 2024")
    commands = parser.add_subparsers(dest="command", required=True)
    p = subcommand(commands, "manifest", "Index LibriSpeech and LibriTTS training splits", "data", "make_manifest")
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--librispeech", type=Path, help="Directory containing train-clean-100 etc.")
    p.add_argument("--libritts", type=Path)
    p.add_argument("--split", action="append", choices=("train-clean-100", "train-clean-360", "train-other-500"))
    p.add_argument("--limit", type=int, help="Sample up to this many utterances proportionally by corpus and split")
    p.add_argument("--seed", type=int, default=2025, help="Random seed for limited manifests")

    p = subcommand(commands, "fit-kmeans", "Cluster WavLM layer-6 features on the training set", "teachers", "fit_kmeans")
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--wavlm", default=Path("checkpoints/wavlm-base"), type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--clusters", type=int, default=500)
    p.add_argument("--max-frames", type=int, default=100_000)
    p.add_argument("--frames-per-utterance", type=int, default=100)
    p.add_argument("--seed", type=int, default=2025)
    device(p)

    p = subcommand(commands, "cache-features", "Cache semantic tokens and frame-level emotion targets", "teachers", "cache_features")
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--wavlm", default=Path("checkpoints/wavlm-base"), type=Path)
    p.add_argument("--emotion2vec", default=Path("checkpoints/emotion2vec-base"), type=Path)
    p.add_argument("--centers", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    device(p)

    p = subcommand(commands, "train", "Train and checkpoint the EASY autoencoder", "training", "train")
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--features", required=True, type=Path)
    p.add_argument("--config", default=Path("configs/paper.json"), type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--resume", type=Path)
    p.add_argument("--steps", type=int, help="Override the total number of training updates, including resumed steps")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--accumulation-steps", type=int, default=1,
                   help="On one device, emulate this many equally sized DDP batch partitions")
    device(p)

    p = subcommand(commands, "build-pool", "Average training speaker embeddings into an anonymization pool", "inference", "build_pool")
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--per-speaker", type=int, default=20)
    p.add_argument("--seed", type=int, default=2025)
    device(p)

    p = subcommand(commands, "render", "Render a manifest as 16 kHz WAV files", "inference", "render_manifest")
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    inference_options(p)

    p = subcommand(commands, "vpc-export", "Export the VoicePrivacy 2024 anonymized Kaldi datasets", "inference", "vpc_export")
    p.add_argument("--vpc", default=Path("sources/Voice-Privacy-Challenge-2024"), type=Path)
    p.add_argument("--data", default=Path("data"), type=Path, help="Relative to the VoicePrivacy repository, or absolute")
    p.add_argument("--suffix", default="_easy")
    p.add_argument("--dataset", action="append", choices=VPC_DATASETS,
                   help="Select one or more splits. Default: all nine.")
    p.add_argument("--sampling-key", choices=("dataset-utterance", "utterance"), default="dataset-utterance",
                   help="Use utterance IDs alone to reproduce manifest rendering")
    inference_options(p)

    p = subcommand(commands, "vpc-evaluate", "Run official VoicePrivacy pre/post evaluation", "evaluation", "evaluate")
    p.add_argument("--vpc", default=Path("sources/Voice-Privacy-Challenge-2024"), type=Path)
    p.add_argument("--data", default=Path("data"), type=Path)
    p.add_argument("--exp", default=Path("exp"), type=Path)
    p.add_argument("--suffix", default="_easy")
    p.add_argument("--python", help="Absolute path to the VoicePrivacy environment Python interpreter")
    p.add_argument("--force", action="store_true")
    p.add_argument("--reconstruction", action="store_true", help="Score reconstructed speech with original ASV weights")

    p = subcommand(commands, "table1", "Compare measured VoicePrivacy scores with paper table 1", "evaluation", "table1")
    p.add_argument("--pre", required=True, type=Path)
    p.add_argument("--post", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--figure", type=Path)
    p.add_argument("--label", default="Local EASY run")

    p = subcommand(commands, "ablations", "Compare averaged measurements with paper table 2 or 3", "evaluation", "ablations")
    p.add_argument("--table", choices=("table2", "table3"), required=True)
    p.add_argument("--run", nargs=3, action="append", required=True, metavar=("VARIANT", "PRE", "POST"))
    p.add_argument("--output", required=True, type=Path)

    p = subcommand(commands, "smoke", "Run a two-step end-to-end check with sample speech", "smoke", "smoke")
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--teachers", action="store_true", help="Load actual teacher checkpoints instead of stand-in targets")
    p.add_argument("--gan", action="store_true", help="Also run HiFi-GAN discriminator updates")
    p.add_argument("--paper-model", action="store_true", help="Use the reproduction model and segment size with batch size 1")
    device(p)

    args = parser.parse_args()
    from importlib import import_module
    module, function = args.action
    run = getattr(import_module(f".{module}", __package__), function)
    if args.command == "manifest":
        from .data import TRAIN_SPLITS
        run(args.output, args.librispeech, args.libritts, args.split or TRAIN_SPLITS, limit=args.limit, seed=args.seed)
    else:
        run(args)


if __name__ == "__main__":
    main()
