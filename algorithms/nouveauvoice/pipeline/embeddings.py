from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch
import torchaudio
import torchaudio.compliance.kaldi as kaldi


class CampPlusExtractor:
    def __init__(self, model_path: str | Path, num_threads: int = 2):
        options = ort.SessionOptions()
        options.intra_op_num_threads = num_threads
        options.graph_optimization_level = (
            ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        )
        self.session = ort.InferenceSession(
            str(model_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name

    def extract_from_waveform(
        self,
        waveform: np.ndarray | torch.Tensor,
        sample_rate: int,
    ) -> np.ndarray:
        if isinstance(waveform, np.ndarray):
            waveform = torch.from_numpy(waveform)
        waveform = waveform.float()
        if waveform.ndim == 2 and waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)
        if sample_rate != 16000:
            waveform = torchaudio.functional.resample(
                waveform,
                int(sample_rate),
                16000,
            )
        waveform = waveform[..., : 16000 * 12]
        feature = kaldi.fbank(
            waveform,
            num_mel_bins=80,
            dither=0.0,
            sample_frequency=16000,
        )
        feature = feature - feature.mean(dim=0, keepdim=True)
        output = self.session.run(
            None,
            {self.input_name: feature.unsqueeze(0).detach().cpu().numpy()},
        )[0]
        return np.asarray(output, dtype=np.float32).reshape(-1)[:192]

    def extract_from_file(self, path: str | Path) -> np.ndarray:
        waveform, sample_rate = sf.read(str(path), dtype="float32")
        return self.extract_from_waveform(waveform, sample_rate)

    def extract_from_bytes(
        self,
        audio_bytes: bytes,
        max_seconds: float = 8.0,
    ) -> tuple[np.ndarray, int, np.ndarray]:
        waveform, sample_rate = sf.read(
            io.BytesIO(audio_bytes),
            dtype="float32",
        )
        if waveform.ndim > 1:
            waveform = waveform.mean(axis=1)
        waveform = waveform[: int(sample_rate * max_seconds)]
        embedding = self.extract_from_waveform(waveform, sample_rate)
        return embedding, sample_rate, waveform
