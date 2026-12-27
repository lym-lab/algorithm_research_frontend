import hashlib
from io import BytesIO

import numpy as np
import torch

from cmw import ROOT, Generator, AudioEncoder, verify_weights

EXPECTED_SHA256 = {
    "facial": "fb6e35a66221ad9fb101750d6be310735cfb89faa96c55d57619c40996c3838a",
    "random": "9bd61befb73bd5f352ed80d62ac4d4dfe3a32dfd33ab79adadf4f651fc326131",
    "none": "9fc2a003686c18d68e9ce9423419144a33622c46d1af6c9a91aa9744c0e1736b",
}


def load_model(mask):
    raw = (
        ROOT / "training" / "runs" / ("matched160_" + mask) / "latest.pt"
    ).read_bytes()
    if hashlib.sha256(raw).hexdigest() != EXPECTED_SHA256[mask]:
        raise ValueError("权重摘要不匹配：" + mask)
    with torch.serialization.safe_globals(
        [
            np.core.multiarray._reconstruct,
            np.ndarray,
            np.dtype,
            type(np.dtype("uint32")),
        ]
    ):
        ck = torch.load(BytesIO(raw), weights_only=True, map_location="cpu")
    if ck["step"] != 10000 or ck["config"]["mask"] != mask:
        raise ValueError("快照中的步数或掩码类型不匹配")
    g = Generator()
    e = AudioEncoder()
    g.load_state_dict(ck["generator"], strict=True)
    e.load_state_dict(
        {
            key.removeprefix("encoder_q."): v
            for key, v in ck["moco"].items()
            if key.startswith("encoder_q.")
        },
        strict=True,
    )
    return g.eval(), e.eval()


if __name__ == "__main__":
    torch.set_num_threads(2)
    for mask in EXPECTED_SHA256:
        g, e = load_model(mask)
        if mask == "facial":
            file = ROOT / "weights" / "t005_facial.npz"
            verify_weights(file)
            with np.load(file, allow_pickle=False) as data:
                state = {
                    p + k: v.numpy()
                    for p, m in [("generator.", g), ("encoder.", e)]
                    for k, v in m.state_dict().items()
                }
                if set(state) != set(data.files) or any(
                    not np.array_equal(v, data[k]) for k, v in state.items()
                ):
                    raise ValueError("导出张量与训练快照不一致")
            print("已核对的 NPZ 张量数：", len(state))
        print(mask, "第 10000 步快照校验通过")
