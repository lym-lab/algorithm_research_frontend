"""Train an interpretable prosody-only speaker leakage probe."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from diffanon.alignment import get_alignment, read_jsonl_alignments
from diffanon.audio import load_wav
from diffanon.data import manifest_path
from diffanon.leakage import (
    PATTERN_NAMES,
    ProsodyLeakageProbe,
    ProsodyLeakageProbeConfig,
    collate_probe_batch,
    extract_prosody_patterns,
    save_leakage_probe,
    word_rhythm_features,
)


def read_manifest(path: Path) -> list[tuple[Path, str]]:
    rows: list[tuple[Path, str]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        columns = line.split("\t")
        if len(columns) < 2 or not columns[1].strip():
            raise ValueError(f"{path}:{line_number} needs WAV<TAB>speaker_id")
        rows.append((manifest_path(path, columns[0]), columns[1].strip()))
    if not rows:
        raise ValueError(f"no utterances in {path}")
    return rows


class LeakageDataset(Dataset):
    def __init__(self, manifest: Path, speaker_to_id: dict[str, int], sample_rate: int,
                 hop_length: int, frame_length: int, alignments: Path | None = None,
                 cache_patterns: bool = False):
        self.manifest = manifest
        self.rows = read_manifest(manifest)
        unknown = sorted({speaker for _, speaker in self.rows} - set(speaker_to_id))
        if unknown:
            raise ValueError(f"unknown speakers in {manifest}: {unknown}")
        self.speaker_to_id = speaker_to_id
        self.sample_rate = sample_rate
        self.hop_length = hop_length
        self.frame_length = frame_length
        self.alignment_records = read_jsonl_alignments(alignments) if alignments else None
        self.cache_patterns = cache_patterns
        self.cache: dict[int, torch.Tensor] = {}

    def __len__(self) -> int:
        return len(self.rows)

    def _patterns(self, index: int) -> torch.Tensor:
        if index in self.cache:
            return self.cache[index]
        path, _ = self.rows[index]
        waveform = load_wav(path, self.sample_rate)
        patterns = extract_prosody_patterns(
            waveform, self.sample_rate, self.hop_length, self.frame_length,
        )[0]
        if self.alignment_records is not None:
            alignment = get_alignment(self.alignment_records, path, self.manifest)
            rhythm = word_rhythm_features(
                alignment, patterns.shape[0], waveform.numel() / self.sample_rate,
            )
            patterns[:, -2:] = torch.from_numpy(rhythm)
        if self.cache_patterns:
            self.cache[index] = patterns
        return patterns

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        path, speaker = self.rows[index]
        return {
            "patterns": self._patterns(index),
            "speaker": torch.tensor(self.speaker_to_id[speaker]),
            "key": path.stem,
        }


@torch.no_grad()
def evaluate(model: ProsodyLeakageProbe, loader: DataLoader,
             device: torch.device) -> tuple[float, float]:
    model.eval()
    total_loss = total_correct = total = 0
    for batch in loader:
        patterns = batch["patterns"].to(device)
        mask = batch["frame_mask"].to(device)
        labels = batch["speaker"].to(device)
        logits = model(patterns, mask)
        total_loss += float(F.cross_entropy(logits, labels, reduction="sum"))
        total_correct += int((logits.argmax(dim=-1) == labels).sum())
        total += labels.numel()
    return total_loss / max(total, 1), total_correct / max(total, 1)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True,
                   help="training WAV<TAB>speaker_id manifest")
    p.add_argument("--valid-manifest", type=Path)
    p.add_argument("--alignments", type=Path,
                   help="optional training phone/word JSONL; only words are used")
    p.add_argument("--valid-alignments", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--hidden-dim", type=int, default=64)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--sample-rate", type=int, default=16_000)
    p.add_argument("--hop-length", type=int, default=320)
    p.add_argument("--frame-length", type=int, default=640)
    p.add_argument("--cache-patterns", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    if args.epochs <= 0 or args.batch_size <= 0:
        raise ValueError("epochs and batch size must be positive")
    if bool(args.valid_alignments) and not args.valid_manifest:
        raise SystemExit("--valid-alignments requires --valid-manifest")
    torch.manual_seed(args.seed)
    speakers = sorted({speaker for _, speaker in read_manifest(args.manifest)})
    if len(speakers) < 2:
        raise ValueError("the probe requires at least two training speakers")
    speaker_to_id = {speaker: index for index, speaker in enumerate(speakers)}
    train_ds = LeakageDataset(
        args.manifest, speaker_to_id, args.sample_rate, args.hop_length,
        args.frame_length, args.alignments, args.cache_patterns,
    )
    valid_ds = LeakageDataset(
        args.valid_manifest, speaker_to_id, args.sample_rate, args.hop_length,
        args.frame_length, args.valid_alignments, args.cache_patterns,
    ) if args.valid_manifest else train_ds
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_ds, args.batch_size, shuffle=True, collate_fn=collate_probe_batch,
        generator=generator,
    )
    valid_loader = DataLoader(
        valid_ds, args.batch_size, shuffle=False, collate_fn=collate_probe_batch,
    )
    device = torch.device(args.device)
    model = ProsodyLeakageProbe(ProsodyLeakageProbeConfig(
        pattern_dim=len(PATTERN_NAMES), hidden_dim=args.hidden_dim,
        layers=args.layers, num_speakers=len(speakers), dropout=args.dropout,
    )).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    best_accuracy = -1.0
    best_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = examples = 0
        for batch in train_loader:
            patterns = batch["patterns"].to(device)
            mask = batch["frame_mask"].to(device)
            labels = batch["speaker"].to(device)
            loss = F.cross_entropy(model(patterns, mask), labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            running_loss += float(loss.detach()) * labels.numel()
            examples += labels.numel()
        valid_loss, valid_accuracy = evaluate(model, valid_loader, device)
        record = {
            "epoch": epoch, "train_loss": running_loss / max(examples, 1),
            "valid_loss": valid_loss, "valid_accuracy": valid_accuracy,
        }
        history.append(record)
        print(json.dumps(record), flush=True)
        if valid_accuracy > best_accuracy or (
                valid_accuracy == best_accuracy and valid_loss < best_loss):
            best_accuracy = valid_accuracy
            best_loss = valid_loss
            best_state = {key: value.detach().cpu().clone()
                          for key, value in model.state_dict().items()}
    assert best_state is not None
    model.load_state_dict(best_state)
    extraction = {
        "sample_rate": args.sample_rate, "hop_length": args.hop_length,
        "frame_length": args.frame_length, "uses_word_alignment": bool(args.alignments),
    }
    save_leakage_probe(
        args.output, model.cpu(), speakers, extraction,
        {"best_valid_accuracy": best_accuracy, "best_valid_loss": best_loss,
         "history": history},
    )
    print(json.dumps({"saved": str(args.output), "speakers": len(speakers),
                      "best_valid_accuracy": best_accuracy}, indent=2))


if __name__ == "__main__":
    main()
