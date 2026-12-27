import struct
import zipfile
import argparse
import hashlib
from pathlib import Path
from io import BytesIO
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
TRAIN_SHA = "fb6e35a66221ad9fb101750d6be310735cfb89faa96c55d57619c40996c3838a"


def main():
    parser = argparse.ArgumentParser(description="从面部掩码快照导出推理权重")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "exported/t005_facial.npz"
    )
    args = parser.parse_args()
    raw = args.checkpoint.read_bytes()
    if hashlib.sha256(raw).hexdigest() != TRAIN_SHA:
        raise SystemExit("只接受本组已核验的 matched160_facial 训练快照。")
    with torch.serialization.safe_globals(
        [
            np.core.multiarray._reconstruct,
            np.ndarray,
            np.dtype,
            type(np.dtype("uint32")),
        ]
    ):
        data = torch.load(BytesIO(raw), weights_only=True, map_location="cpu")
    if data["step"] != 10000 or data["config"]["mask"] != "facial":
        raise SystemExit("训练配置不符。")
    arrays = {"generator." + k: v.numpy() for k, v in data["generator"].items()}
    arrays.update(
        {
            "encoder." + k.removeprefix("encoder_q."): v.numpy()
            for k, v in data["moco"].items()
            if k.startswith("encoder_q.")
        }
    )
    output = BytesIO()
    # 沿用原始 NPZ 的平台标识和 ZIP64 扩展字段。
    with zipfile.ZipFile(output, "w", allowZip64=True) as archive:
        for name, array in sorted(arrays.items()):
            entry = zipfile.ZipInfo(name + ".npy")
            entry.create_system = 3
            member = BytesIO()
            np.lib.format.write_array(member, array, allow_pickle=False)
            size = member.tell()
            entry.extra = struct.pack("<HHQQ", 1, 16, size, size)
            archive.writestr(entry, member.getvalue())
            entry.extra = b""
    buf = output.getvalue()
    expected = (ROOT / "weights.sha256").read_text("ascii").split()[0]
    if hashlib.sha256(buf).hexdigest() != expected:
        raise SystemExit("导出文件与已验证版本不一致。请检查 NumPy 版本。")
    if args.output.exists() and args.output.read_bytes() != buf:
        raise SystemExit("目标路径已有其他文件。请指定 --output。")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_bytes(buf)
    print(args.output, expected)


if __name__ == "__main__":
    main()
