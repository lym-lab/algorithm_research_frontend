"""Train FP32 LOH on cached speaker embeddings and evaluate held-out speakers."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from loh import LOH, WeightedAAM, cosine_loss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("data/embeddings.npz"))
    parser.add_argument("--output", type=Path, default=Path("runs/short"))
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=50)
    parser.add_argument("--cosine-weight", type=float, default=20)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cache = np.load(args.cache)
    provenance_key = "encoder_provenance" if "encoder_provenance" in cache else "ecapa_provenance"
    if provenance_key not in cache:
        raise ValueError("Embedding cache has no encoder provenance; verify its metadata or regenerate it.")
    provenance = json.loads(cache[provenance_key].item())
    speakers, split = cache["speakers"], cache["split"]
    sets = {s: set(speakers[split == s]) for s in ("train", "val", "test")}
    if any(not group for group in sets.values()) or sum(map(len, sets.values())) != len(set.union(*sets.values())):
        raise ValueError("Expected three nonempty speaker-disjoint sets")
    class_ids = {str(s): i for i, s in enumerate(sorted(sets["train"]))}
    vectors = torch.as_tensor(cache["x"], dtype=torch.float32, device=args.device)
    train = vectors[split == "train"]
    val = vectors[split == "val"]
    labels = torch.tensor([class_ids[s] for s in speakers[split == "train"]], device=args.device)
    dim = vectors.shape[1]
    if dim != provenance.get("dim", 192):
        raise ValueError("Embedding width differs from encoder metadata")
    model = LOH(dim=dim).to(args.device)
    model.mean.copy_(train.mean(dim=0))
    head = WeightedAAM(len(class_ids), dim=dim).to(args.device)
    optimizer = torch.optim.Adam([*model.parameters(), *head.parameters()], lr=args.lr)
    args.output.mkdir(parents=True, exist_ok=True)
    history = []
    for epoch in range(1, args.epochs + 1):
        terms = torch.zeros(2, device=args.device)
        for indices in torch.randperm(len(train), device=args.device).split(args.batch_size):
            original = train[indices]
            anonymized = model(original)
            ce = head(original, anonymized, labels[indices])
            cos = cosine_loss(original, anonymized, args.cosine_weight)
            loss = ce + cos
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss in epoch {epoch}")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            terms += len(indices) * torch.stack((ce.detach(), cos.detach()))
        ce, cos = (terms / len(train)).tolist()
        with torch.inference_mode():
            val_cosine = F.cosine_similarity(val, model(val)).mean().item()
        row = dict(epoch=epoch, loss=ce + cos, w_aam=ce, weighted_cosine=cos, val_cosine=val_cosine)
        history.append(row)
        print(json.dumps(row), flush=True)
        checkpoint = dict(model=model.state_dict(), head=head.state_dict(), optimizer=optimizer.state_dict(),
                          class_ids=class_ids, epoch=epoch, cache=str(args.cache), seed=args.seed, device=args.device,
                          dim=dim, lr=args.lr, batch_size=args.batch_size,
                          cosine_weight=args.cosine_weight)
        checkpoint[provenance_key] = provenance
        temporary = args.output / "checkpoint.tmp"
        torch.save(checkpoint, temporary)
        temporary.replace(args.output / "checkpoint.pt")
        with (args.output / "loss.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(history)

    with torch.inference_mode():
        test = vectors[split == "test"]
        anonymous = model(test)
        cosines = F.cosine_similarity(test, anonymous)
        error = ((test-model.mean).norm(dim=-1) - (anonymous-model.mean).norm(dim=-1)).abs()
        summary = dict(test_cosine_mean=cosines.mean().item(), test_cosine_min=cosines.min().item(),
                       test_cosine_max=cosines.max().item(), maximum_centered_norm_error=error.max().item(),
                       test_utterances=len(test), test_speakers=len(sets["test"]), training_device=args.device)
        print(json.dumps(summary), flush=True)
        (args.output / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        np.savez_compressed(args.output / "test_vectors.npz", original=test.cpu().numpy(),
                            anonymous=anonymous.cpu().numpy(), cosine=cosines.cpu().numpy(),
                            speakers=speakers[split == "test"], paths=cache["paths"][split == "test"])


if __name__ == "__main__":
    main()
