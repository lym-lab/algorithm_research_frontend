from __future__ import annotations

import hashlib
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from .config import ServiceConfig


@dataclass(frozen=True)
class InferenceResult:
    target_speaker: str
    hubert_frames: int
    collapsed_units: int
    output_duration_seconds: float
    device: str
    generator_step: int | None
    selection: dict | None = None


class InferenceEngine(Protocol):
    def metadata(self) -> dict[str, Any]:
        """返回模型信息。"""

    def process(
        self,
        *,
        input_path: Path,
        output_path: Path,
        method_id: str,
        seed: int,
        input_sha256: str,
        scenario: str = "DU-orig-nt",
        candidates: int = 1,
    ) -> InferenceResult:
        """处理单条录音。"""

    def close(self) -> None:
        """释放推理资源。"""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sampling_key(method_id: str) -> str:
    # 保留首版抽样顺序，切换场景时仍使用同一组候选人。
    return f"{method_id}_du_orig_nt" if method_id == "n019" else method_id


def select_target_key(
    target_keys: list[str],
    *,
    seed: int,
    input_sha256: str,
    method_id: str,
) -> tuple[str, int]:
    keys = sorted(set(target_keys))
    if not keys:
        raise ValueError("Target bank is empty")
    if seed < 0:
        raise ValueError("seed must be non-negative")
    if len(input_sha256) != 64 or any(
        char not in "0123456789abcdef" for char in input_sha256.lower()
    ):
        raise ValueError("input_sha256 must be a SHA256 digest")
    material = f"{seed}:{input_sha256.lower()}:{sampling_key(method_id)}".encode("utf-8")
    digest = hashlib.sha256(material).digest()
    index = int.from_bytes(digest[:8], "big") % len(keys)
    return keys[index], index


class N019Backend:
    def __init__(self, config: ServiceConfig) -> None:
        import numpy as np
        import torch

        self.du_dir = os.getenv("N019_DU_ASSETS")
        if self.du_dir:
            import json
            from dataclasses import replace

            folder = Path(self.du_dir)
            hashes = json.loads(Path(__file__).with_name("du_hashes.json").read_text())
            manifest = os.getenv("N019_MODEL_MANIFEST")
            if manifest:
                local = json.loads(Path(manifest).read_text(encoding="utf-8"))
                if "kmeans_k200.npz" in local:
                    config = replace(
                        config, codebook_sha256=local.pop("kmeans_k200.npz")
                    )
                if set(local) != set(hashes):
                    raise ValueError("Incomplete model manifest")
                hashes = local
            for name, expected in hashes.items():
                if sha256_file(folder / name) != expected:
                    raise ValueError(f"Unexpected model hash for {name}")
            config = replace(
                config,
                vocoder=folder / "nt_vocoder.pt",
                vocoder_sha256=hashes["nt_vocoder.pt"],
                target_bank=folder / "nt_target_bank.npz",
                target_bank_sha256=hashes["nt_target_bank.npz"],
            )
        self.config = config
        self._torch = torch
        self._np = np
        self._validate_files()
        if sha256_file(config.codebook) != config.codebook_sha256:
            raise ValueError("Unexpected codebook hash for kmeans_k200.npz")
        if (
            config.hubert_sha256
            and sha256_file(config.hubert_model / "pytorch_model.bin")
            != config.hubert_sha256
        ):
            raise ValueError("Unexpected HuBERT hash")
        if not self.du_dir:
            for path, expected in (
                (config.vocoder, config.vocoder_sha256),
                (config.target_bank, config.target_bank_sha256),
            ):
                if sha256_file(path) != expected:
                    raise ValueError(f"Unexpected model hash for {path.name}")

        if config.device == "auto":
            device_name = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            device_name = config.device
        if device_name == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("N019_DEVICE=cuda but CUDA is unavailable")
        self.device = torch.device(device_name)

        from n019.units import HubertFrameExtractor, KMeansCodebook
        from n019.vocoder import load_generator

        self.codebook = KMeansCodebook.load(config.codebook)
        if self.codebook.centroids.shape != (200, 768):
            raise ValueError(
                "Expected a (200, 768) K=200 codebook, got "
                f"{tuple(self.codebook.centroids.shape)}"
            )

        self.extractor = HubertFrameExtractor(
            config.hubert_model,
            self.device,
            layer=6,
        )
        self.generator, self.checkpoint = load_generator(
            config.vocoder,
            self.device,
        )
        if int(self.checkpoint["config"]["speaker_dim"]) != 250:
            raise ValueError("DU-orig-nt requires a 250-D NT vocoder")

        archive = np.load(config.target_bank, allow_pickle=False)
        try:
            target_keys = sorted(archive.files)
            if not target_keys:
                raise ValueError("Target bank is empty")
            embeddings: dict[str, Any] = {}
            for key in target_keys:
                value = torch.from_numpy(archive[key].astype(np.float32, copy=True))
                if value.ndim != 1 or value.numel() != 250:
                    raise ValueError(f"Target {key} must contain one 250-D embedding")
                if not bool(torch.isfinite(value).all()):
                    raise ValueError(f"Target embedding is non-finite: {key}")
                embeddings[key] = value
        finally:
            archive.close()
        self.target_keys = target_keys
        self.target_embeddings = embeddings

        self.banks = {"nt": embeddings}
        self.generators = {"nt": (self.generator, self.checkpoint.get("step"))}
        self.durations = {}
        self.scenarios = ["DU-orig-nt"]
        if self.du_dir:
            from n019.duration import load_duration_checkpoint

            with np.load(folder / "ecapa_target_bank.npz", allow_pickle=False) as bank:
                self.banks["ecapa"] = {
                    k: torch.from_numpy(bank[k].astype(np.float32).reshape(-1))
                    for k in target_keys
                }
            if not all(
                v.numel() == 192 and torch.isfinite(v).all()
                for v in self.banks["ecapa"].values()
            ):
                raise ValueError("Invalid ECAPA target")
            gen, ck = load_generator(folder / "ecapa_vocoder.pt", self.device)
            self.generators["ecapa"] = (gen, ck.get("step"))
            for mode, name in [
                ("pred", "pred_duration.pt"),
                ("nt", "nt_duration.pt"),
                ("ecapa", "ecapa_duration.pt"),
            ]:
                self.durations[mode] = load_duration_checkpoint(
                    folder / name, device=self.device
                )[0]
            self.scenarios = [
                f"DU-{x}-{y}"
                for y in self.generators
                for x in ["orig", "pred", "nt", "ecapa"]
            ]
        self._asset_hashes = {
            "hubert_pytorch_model_bin": self._sha256_optional(
                config.hubert_model / "pytorch_model.bin"
            ),
            "codebook": sha256_file(config.codebook),
            "vocoder": sha256_file(config.vocoder),
            "target_bank": sha256_file(config.target_bank),
        }
        if self.du_dir:
            self._asset_hashes.update(hashes)
        self._loaded_at = int(time.time())
        if os.getenv("N019_STATIC_DIR"):
            self.optimize_inference()
            import ctypes

            self.trim = ctypes.CDLL("libc.so.6").malloc_trim
            self.trim(0)

    def optimize_inference(self) -> None:
        if getattr(self, "_optimized", False):
            return
        extractor = self.extractor
        model = extractor.model
        if getattr(model.config, "do_stable_layer_norm", False):
            raise ValueError("Truncation would change the final layer norm")
        model.encoder.layers = model.encoder.layers[: extractor.layer]
        extractor.keep_frames_on_device = True
        self.codebook.centroids = self.codebook.centroids.to(self.device)
        for gen, _ in self.generators.values():
            gen.remove_weight_norm()
        self._optimized = True

    def _validate_files(self) -> None:
        required = {
            "HuBERT directory": self.config.hubert_model,
            "codebook": self.config.codebook,
            "vocoder": self.config.vocoder,
            "target bank": self.config.target_bank,
        }
        for label, path in required.items():
            if not path.exists():
                raise FileNotFoundError(f"Missing {label}: {path}")
        if not self.config.hubert_model.is_dir():
            raise ValueError("N019_HUBERT_MODEL must be a directory")
        for label, path in (
            ("codebook", self.config.codebook),
            ("vocoder", self.config.vocoder),
            ("target bank", self.config.target_bank),
        ):
            if not path.is_file():
                raise ValueError(f"N019 {label} must be a file: {path}")

    @staticmethod
    def _sha256_optional(path: Path) -> str | None:
        return sha256_file(path) if path.is_file() else None

    def metadata(self) -> dict[str, Any]:
        import torch
        import transformers

        device_name = str(self.device)
        if self.device.type == "cuda":
            device_name = torch.cuda.get_device_name(self.device)
        return {
            "service": "du-studio" if self.du_dir else "n019",
            "scenarios": self.scenarios,
            "duration_candidates": [1, 2, 4] if self.du_dir else [1],
            "scenario": self.config.scenario,
            "duration_mode": "orig",
            "target_selection": (
                "sorted training-visible speaker keys; "
                "sha256(seed:input_sha256:sampling_key) modulo target count"
            ),
            "candidate_reranking": False,
            "residual_embedding": False,
            "target_rhythm_blending": False,
            "source_metadata_used": False,
            "device": str(self.device),
            "device_name": device_name,
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "cuda_version": torch.version.cuda,
            "generator_step": self.checkpoint.get("step"),
            "target_speakers": len(self.target_keys),
            "assets_sha256": self._asset_hashes,
            "loaded_at_unix": self._loaded_at,
        }

    def process(
        self,
        *,
        input_path: Path,
        output_path: Path,
        method_id: str,
        seed: int,
        input_sha256: str,
        scenario: str = "DU-orig-nt",
        candidates: int = 1,
    ) -> InferenceResult:
        import torch

        from n019.audio import (
            SAMPLE_RATE,
            collapse_consecutive,
            expand_units,
            load_audio_16k,
            save_audio,
        )

        t0 = time.monotonic()
        waveform = load_audio_16k(input_path)
        frames, output_lengths = self.extractor.extract([waveform])
        if not frames or output_lengths[0] <= 0:
            raise RuntimeError("HuBERT produced no frames")
        labels = self.codebook.assign(frames[0], device=self.device)
        if labels.numel() == 0:
            raise RuntimeError("K-means produced no units")
        if int(labels.min()) < 0 or int(labels.max()) >= 200:
            raise RuntimeError("K-means produced an invalid unit ID")
        units, source_durations = collapse_consecutive(labels)
        t1 = time.monotonic()
        if units.numel() == 0:
            raise RuntimeError("No non-empty units were extracted")
        if scenario not in self.scenarios:
            raise ValueError("Scenario unavailable")
        _, rhythm, voice = scenario.split("-")
        generator, step = self.generators[voice]
        target_speaker, _target_index = select_target_key(
            self.target_keys,
            seed=seed,
            input_sha256=input_sha256,
            method_id=method_id,
        )
        if candidates not in (1, 2, 4) or (
            candidates > 1 and rhythm not in ("nt", "ecapa")
        ):
            raise ValueError("Unsupported duration selection")
        selection = None
        with torch.inference_mode():
            durations = source_durations
            if rhythm != "orig":
                from n019.audio import (
                    sanitize_predicted_durations,
                    round_durations_with_residual,
                )

                def predict(mode, key):
                    speaker = (
                        None
                        if mode == "pred"
                        else self.banks[mode][key][None].to(self.device)
                    )
                    prediction = self.durations[mode](
                        units[None].to(self.device), speaker
                    )[0].cpu()
                    return round_durations_with_residual(
                        sanitize_predicted_durations(prediction)[0], minimum_one=True
                    )

                if candidates == 1:
                    durations = predict(rhythm, target_speaker)
                else:
                    # 不同候选数共用同一抽样顺序。
                    remaining = [k for k in self.target_keys if k != target_speaker]
                    prefix = f"{seed}:{input_sha256}:{sampling_key(method_id)}:"
                    remaining.sort(
                        key=lambda k: hashlib.sha256((prefix + k).encode()).digest()
                    )
                    keys = [target_speaker] + remaining[: candidates - 1]
                    ref = int(predict("pred", None).sum())
                    options = [predict(rhythm, k) for k in keys]
                    totals = [int(x.sum()) for x in options]
                    best = min(range(candidates), key=lambda i: abs(totals[i] - ref))
                    target_speaker, durations = keys[best], options[best]
                    selection = dict(
                        reference_frames=ref,
                        frames=totals,
                        selected_index=best,
                        candidate_ids=keys,
                        frame_ms=20,
                    )
            target_embedding = (
                self.banks[voice][target_speaker].unsqueeze(0).to(self.device)
            )
            expanded = expand_units(units, durations).unsqueeze(0)
            if hasattr(self, "trim") and expanded.size(1) > 256:
                # 两端补上下文，合成后只保留中间段。
                pieces = []
                for start in range(0, expanded.size(1), 192):
                    end = min(start + 192, expanded.size(1))
                    left = max(0, start - 32)
                    part = generator(
                        expanded[:, left : end + 32].to(self.device), target_embedding
                    )[0, 0]
                    pieces.append(
                        part[(start - left) * 320 : (end - left) * 320].clone()
                    )
                generated = torch.cat(pieces)
            else:
                generated = generator(expanded.to(self.device), target_embedding)[0, 0]
        generated = generated.float().cpu()
        if not bool(torch.isfinite(generated).all()):
            raise RuntimeError("Generator produced non-finite audio")
        temporary = output_path.with_suffix(".part.wav")
        save_audio(temporary, generated)
        os.replace(temporary, output_path)
        if hasattr(self, "trim"):
            self.trim(0)
            print("DU features / synthesis", t1 - t0, time.monotonic() - t1, flush=True)
        return InferenceResult(
            target_speaker=target_speaker,
            hubert_frames=int(output_lengths[0]),
            collapsed_units=int(units.numel()),
            output_duration_seconds=float(generated.numel() / SAMPLE_RATE),
            device=str(self.device),
            generator_step=step,
            selection=selection,
        )

    def close(self) -> None:
        self.generator.cpu()
        del self.extractor
        del self.generator
        if self.device.type == "cuda":
            self._torch.cuda.empty_cache()
