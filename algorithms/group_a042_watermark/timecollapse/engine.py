import torch

from .config import from_dict
from .data import make_features
from .model import TemporalDecoder
from .watermarkers import grid_baseline, resolve_device


def make_decoder(config):
    return TemporalDecoder(config.input_dim, config.messages, config.model, config.slot_seconds)


def load_decoder(path, device="cpu"):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("format_version") != 1:
        raise ValueError("unsupported checkpoint format")
    raw = dict(saved["config"])
    raw["train"] = dict(raw.get("train", {}))
    # Old archives used strict joint-exact selection and coupled validation coverage.
    raw["train"].setdefault("checkpoint_selection", "exact")
    raw["train"].setdefault("validation_partial_probability",
                            raw["train"].get("partial_probability", 0.5))
    config = from_dict(raw)
    config.device = device
    model = make_decoder(config).to(resolve_device(device))
    model.load_state_dict(saved["model"], strict=True)
    model.eval()
    return model, config, saved


@torch.inference_mode()
def decode_audio(audio, model, config, watermarker):
    scores = watermarker.soft_read(audio)
    features = make_features(scores, config.messages, config.slot_seconds, config.model.slot_flags)
    tensor = torch.as_tensor(features, device=next(model.parameters()).device)[None]
    prediction = model(tensor)
    grid, grid_score = grid_baseline(scores, config.messages, config.slot_seconds)
    return {"backend": config.backend, "task": config.task,
            "messages": (prediction["payload"][0] >= 0).int().cpu().tolist(),
            "presence_score": float(prediction["presence"].sigmoid()[0]),
            "grid_messages": grid.tolist(), "grid_score": grid_score,
            "attention": prediction["attention"][0].cpu().tolist(), "window_scores": scores.tolist()}
