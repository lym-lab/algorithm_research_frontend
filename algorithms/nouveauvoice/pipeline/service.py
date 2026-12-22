from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import torch

from nvae.metrics import pair_cosine_similarity
from nvae.model import HierarchicalSpeakerNVAE
from pipeline.cosyvoice_backend import (
    CosyVoiceVCBackend,
    resolve_cosyvoice_model_dir,
)
from pipeline.embeddings import CampPlusExtractor


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLING_TEMPERATURE = 2.5


class NouveauVoiceService:
    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        campplus_path: str | Path | None = None,
        load_backend: bool = True,
    ):
        self.checkpoint_path = Path(
            checkpoint_path
            or PROJECT_ROOT / "checkpoints" / "nvae_small.pt"
        )
        if campplus_path is not None:
            self.campplus_path = Path(campplus_path)
        else:
            try:
                self.campplus_path = (
                    resolve_cosyvoice_model_dir() / "campplus.onnx"
                )
            except FileNotFoundError:
                self.campplus_path = Path(
                    r"E:\models\cosyvoice2\campplus.onnx"
                )
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(
                f"NVAE checkpoint not found: {self.checkpoint_path}"
            )
        self.model = HierarchicalSpeakerNVAE.from_checkpoint(
            str(self.checkpoint_path)
        )
        self.extractor = CampPlusExtractor(self.campplus_path)
        self.backend = CosyVoiceVCBackend() if load_backend else None
        default_prompt = PROJECT_ROOT / "assets" / "prompt_neutral.wav"
        self.prompt_wav = default_prompt if default_prompt.exists() else None
        self.output_dir = PROJECT_ROOT / "outputs" / "generated"
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def ensure_backend(self) -> CosyVoiceVCBackend:
        if self.backend is None:
            self.backend = CosyVoiceVCBackend()
        return self.backend

    def generate_pseudo_embedding(
        self,
        original_embedding: np.ndarray,
        strength: int,
        seed: int,
    ) -> np.ndarray:
        generator = torch.Generator().manual_seed(int(seed))
        original = torch.from_numpy(original_embedding).float().reshape(1, -1)
        pseudo = self.model.anonymize(
            original,
            strength=int(strength),
            generator=generator,
            temperature=SAMPLING_TEMPERATURE,
        )
        return pseudo.squeeze(0).numpy()

    def generate_anonymized_audio(
        self,
        source_wav: str | Path,
        strength: int = 6,
        seed: int = 42,
    ) -> tuple[str, dict[str, Any]]:
        source_wav = Path(source_wav).resolve()
        if not source_wav.exists():
            raise FileNotFoundError(f"Source audio not found: {source_wav}")

        started = time.time()
        original_embedding = self.extractor.extract_from_file(source_wav)
        pseudo_embedding = self.generate_pseudo_embedding(
            original_embedding,
            strength=int(strength),
            seed=int(seed),
        )

        output_path = (
            self.output_dir
            / f"anon_{int(strength)}_{int(seed)}_{uuid.uuid4().hex[:8]}.wav"
        )
        conversion = self.ensure_backend().convert(
            source_wav,
            pseudo_embedding,
            output_path,
            prompt_wav=self.prompt_wav,
        )
        output_embedding = self.extractor.extract_from_file(output_path)

        cosine_source_pseudo = float(
            pair_cosine_similarity(
                original_embedding.reshape(1, -1),
                pseudo_embedding.reshape(1, -1),
            )[0]
        )
        cosine_source_output = float(
            pair_cosine_similarity(
                original_embedding.reshape(1, -1),
                output_embedding.reshape(1, -1),
            )[0]
        )
        cosine_pseudo_output = float(
            pair_cosine_similarity(
                pseudo_embedding.reshape(1, -1),
                output_embedding.reshape(1, -1),
            )[0]
        )
        metrics = {
            "mode": "CosyVoice2-NV simplified reproduction",
            "strength_groups": int(strength),
            "seed": int(seed),
            "sampling_temperature": SAMPLING_TEMPERATURE,
            "source": str(source_wav),
            "output": str(output_path),
            "cosine_source_vs_pseudo_embedding": cosine_source_pseudo,
            "cosine_source_vs_anonymized_output": cosine_source_output,
            "cosine_pseudo_vs_anonymized_output": cosine_pseudo_output,
            "privacy_gap": float(1.0 - cosine_source_output),
            "duration_seconds": conversion["duration_seconds"],
            "conversion_seconds": conversion["elapsed_seconds"],
            "total_seconds": float(time.time() - started),
            "device": conversion["device"],
        }
        return str(output_path), metrics
