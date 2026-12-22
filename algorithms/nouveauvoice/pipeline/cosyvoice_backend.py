from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch


PROJECT_ROOT = Path(__file__).resolve().parent.parent
COSYVOICE_REPO = PROJECT_ROOT / "third_party" / "CosyVoice"
MATCHA_REPO = COSYVOICE_REPO / "third_party" / "Matcha-TTS"


def resolve_cosyvoice_model_dir() -> Path:
    candidates = []
    if os.environ.get("COSYVOICE_MODEL_DIR"):
        candidates.append(Path(os.environ["COSYVOICE_MODEL_DIR"]))
    candidates.extend(
        [
            PROJECT_ROOT / "pretrained_models" / "CosyVoice2-0.5B",
            Path(r"E:\models\cosyvoice2"),
        ]
    )
    for candidate in candidates:
        if (candidate / "flow.pt").exists() and (
            candidate / "speech_tokenizer_v2.onnx"
        ).exists():
            return candidate
    raise FileNotFoundError(
        "CosyVoice2 VC weights were not found. Set COSYVOICE_MODEL_DIR "
        "or download flow.pt, hift.pt, campplus.onnx, "
        "speech_tokenizer_v2.onnx and cosyvoice2.yaml."
    )


class CosyVoiceVCBackend:
    def __init__(
        self,
        model_dir: str | Path | None = None,
        use_cuda: bool = True,
    ):
        for path in (COSYVOICE_REPO, MATCHA_REPO):
            path_string = str(path)
            if path_string not in sys.path:
                sys.path.insert(0, path_string)

        from cosyvoice.cli.frontend import CosyVoiceFrontEnd
        from cosyvoice.cli.model import CosyVoice2Model
        from hyperpyyaml import load_hyperpyyaml

        self.model_dir = (
            Path(model_dir).resolve()
            if model_dir
            else resolve_cosyvoice_model_dir()
        )
        self.device = torch.device(
            "cuda" if use_cuda and torch.cuda.is_available() else "cpu"
        )
        self.sample_rate = 24000

        config_path = PROJECT_ROOT / "configs" / "cosyvoice2_vc.yaml"
        with config_path.open("r", encoding="utf-8") as handle:
            configs = load_hyperpyyaml(handle)

        self.frontend = CosyVoiceFrontEnd(
            get_tokenizer=lambda: None,
            feat_extractor=configs["feat_extractor"],
            campplus_model=str(self.model_dir / "campplus.onnx"),
            speech_tokenizer_model=str(
                self.model_dir / "speech_tokenizer_v2.onnx"
            ),
            spk2info="",
            allowed_special=configs["allowed_special"],
        )

        flow = configs["flow"]
        hift = configs["hift"]
        model = CosyVoice2Model(
            torch.nn.Identity(),
            flow,
            hift,
            fp16=False,
        )

        flow_state = torch.load(
            self.model_dir / "flow.pt",
            map_location="cpu",
        )
        flow.load_state_dict(flow_state, strict=True)
        hift_state = {
            key.replace("generator.", ""): value
            for key, value in torch.load(
                self.model_dir / "hift.pt",
                map_location="cpu",
            ).items()
        }
        hift.load_state_dict(hift_state, strict=True)

        model.flow.to(self.device).eval()
        model.hift.to(self.device).eval()
        self.model = model

    @torch.inference_mode()
    def convert(
        self,
        source_wav: str | Path,
        pseudo_speaker_embedding: np.ndarray | torch.Tensor,
        output_path: str | Path,
        prompt_wav: str | Path | None = None,
    ) -> dict[str, Any]:
        source_wav = Path(source_wav).resolve()
        prompt_path = (
            Path(prompt_wav).resolve() if prompt_wav else source_wav
        )
        output_path = Path(output_path).resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)

        started = time.time()
        model_input = self.frontend.frontend_vc(
            str(source_wav),
            str(prompt_path),
            self.sample_rate,
        )
        embedding = torch.as_tensor(
            pseudo_speaker_embedding,
            dtype=torch.float32,
        ).reshape(1, 192)
        model_input["flow_embedding"] = embedding

        output = None
        for item in self.model.tts(
            **model_input,
            stream=False,
            speed=1.0,
        ):
            output = item["tts_speech"]
        if output is None:
            raise RuntimeError("CosyVoice2 produced no audio.")

        waveform = output.detach().cpu().squeeze(0).numpy()
        sf.write(
            str(output_path),
            waveform.astype(np.float32),
            self.sample_rate,
        )
        return {
            "output_path": str(output_path),
            "sample_rate": self.sample_rate,
            "duration_seconds": float(len(waveform) / self.sample_rate),
            "elapsed_seconds": float(time.time() - started),
            "device": str(self.device),
        }
