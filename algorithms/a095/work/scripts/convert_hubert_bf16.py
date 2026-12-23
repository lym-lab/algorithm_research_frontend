import glob
import os
import torch
from safetensors.torch import save_file

snapshot = sorted(glob.glob(os.path.expanduser(
    "~/.cache/huggingface/hub/models--facebook--hubert-large-ll60k/snapshots/*")))[-1]
src = os.path.join(snapshot, "pytorch_model.bin")
dst = os.path.join(snapshot, "model.safetensors")

try:
    state = torch.load(src, map_location="cpu", mmap=True, weights_only=True)
except Exception:
    state = torch.load(src, map_location="cpu", mmap=True)
out = {}
counts = {}
for key, tensor in state.items():
    if tensor.is_floating_point():
        tensor = tensor.to(torch.bfloat16)
    counts[str(tensor.dtype)] = counts.get(str(tensor.dtype), 0) + 1
    # clone breaks any shared storage so safetensors can serialize every entry.
    out[key] = tensor.clone()

save_file(out, dst, metadata={"format": "pt", "source": "pytorch_model.bin cast to bfloat16"})
src_mb = os.path.getsize(src) / 1e6
dst_mb = os.path.getsize(dst) / 1e6
print(f"snapshot={snapshot}")
print(f"saved {dst}")
print(f"tensors={len(out)} dtypes={counts}")
print(f"size: {src_mb:.1f} MB (fp32 bin) -> {dst_mb:.1f} MB (bf16 safetensors)")
