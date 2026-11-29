import sys

import torch
import yaml

from methods import working_directory


class TimbrePipeline:
    def __init__(self, encoder, decoder, sample_rate):
        self.encoder = encoder
        self.decoder = decoder
        self.sample_rate = sample_rate

    def embed(self, audio, bits):
        message = bits.float().unsqueeze(1) * 2 - 1
        return self.encoder.test_forward(audio, message, strength_factor=1.0)[0]

    def decode(self, audio):
        return self.decoder.test_forward(audio) >= 0


def load_timbre(root, device):
    released = root / "TimbreArchive" / "watermarking_model"
    sys.path.insert(0, str(released))
    previous_distortions = sys.modules.pop("distortions", None)
    try:
        from model.conv2_mel_modules2 import Decoder, Encoder
    finally:
        if previous_distortions is not None:
            sys.modules["distortions"] = previous_distortions

    def config(name):
        return yaml.safe_load((released / "config" / f"{name}.yaml").read_text())

    process, model = config("process"), config("model")
    path = root / "TimbreWeights" / "checkpoint_10bit.pth.tar"
    weights = torch.load(path, map_location="cpu", weights_only=True)
    bits = weights["encoder"]["msg_linear_in.fc_layer.fc_layer.linear.weight"].shape[-1]
    if bits != 10:
        raise ValueError(f"Timbre checkpoint has {bits} bits, expected 10")
    shared = (process, model, bits, process["audio"]["win_len"], model["dim"]["embedding"])
    with working_directory(released):
        encoder = Encoder(*shared).to(device).eval()
        decoder = Decoder(*shared).to(device).eval()
    encoder.load_state_dict(weights["encoder"], strict=True)
    decoder.robust = False
    mismatches = decoder.load_state_dict(weights["decoder"], strict=False)
    if mismatches.unexpected_keys or any(not key.startswith("vocoder.") for key in mismatches.missing_keys):
        raise RuntimeError(f"Unexpected Timbre decoder checkpoint keys: {mismatches}")
    print("Timbre watermark payload: 10 native bits.", flush=True)
    return TimbrePipeline(encoder, decoder, process["audio"]["sample_rate"])
