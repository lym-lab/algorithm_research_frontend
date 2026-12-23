import argparse
import sys
from pathlib import Path

import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from maskmark.dataset import SyntheticSpeechDataset
from maskmark.infer import RATE, MaskMarkInference, load_audio
from maskmark.visualize import save_artifacts


def main():
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--input', type=Path)
    source.add_argument('--synthetic-demo', action='store_true')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--key-id', type=int, default=0)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--output-dir', type=Path, default=Path('public/samples/group_a073_maskmark'))
    args = parser.parse_args()
    if args.input and not args.checkpoint:
        parser.error('Supply --checkpoint for real samples')
    torch.manual_seed(73)
    engine = MaskMarkInference(args.checkpoint, args.device)
    audio, rate = load_audio(args.input) if args.input else (SyntheticSpeechDataset()[0], RATE)
    result = engine.process(audio, rate, key_id=args.key_id)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    sf.write(args.output_dir / 'input.wav', result['clean_wav'].numpy(), RATE, subtype='FLOAT')
    save_artifacts(args.output_dir, result)


if __name__ == '__main__':
    main()
