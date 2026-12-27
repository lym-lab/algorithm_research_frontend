from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


VOCODER_SHA256 = "f758e0508a4900e8be8ca85120a29a9764027e83c125abc30fad27611fbd6f95"
CODEBOOK_SHA256 = "a5cc08f707301a1c05da4ab4b00cd280dec66533796a976c3ac4743287eaf446"
TARGET_BANK_SHA256 = "28ffbaec9516cd8f5abbc752b40315b9fe958f7d37dc6b6f4a58bcd28c2540a7"


@dataclass(frozen=True)
class ServiceConfig:
    method_id: str
    scenario: str
    device: str
    hubert_model: Path
    codebook: Path
    vocoder: Path
    target_bank: Path
    results_dir: Path
    max_upload_bytes: int
    min_duration_seconds: float
    max_duration_seconds: float
    result_ttl_seconds: int
    target_seed: int
    public_base_url: str | None
    vocoder_sha256: str
    codebook_sha256: str
    target_bank_sha256: str
    hubert_sha256: str | None

    @classmethod
    def from_env(cls) -> "ServiceConfig":
        config = cls(
            method_id=os.environ.get(
                "N019_SERVICE_METHOD_ID",
                "n019",
            ),
            scenario="DU-orig-nt",
            device=os.environ.get("N019_DEVICE", "auto"),
            hubert_model=Path(
                os.environ.get(
                    "N019_HUBERT_MODEL",
                    "/opt/n019/models/hubert",
                )
            ),
            codebook=Path(
                os.environ.get(
                    "N019_CODEBOOK",
                    "/opt/n019/assets/kmeans_k200.npz",
                )
            ),
            vocoder=Path(
                os.environ.get(
                    "N019_VOCODER",
                    "/opt/n019/models/nt_vocoder.pt",
                )
            ),
            target_bank=Path(
                os.environ.get(
                    "N019_TARGET_BANK",
                    "/opt/n019/assets/nt_target_bank.npz",
                )
            ),
            results_dir=Path(
                os.environ.get("N019_RESULTS_DIR", "/var/lib/n019/results")
            ),
            max_upload_bytes=int(
                os.environ.get("N019_MAX_UPLOAD_BYTES", str(20 * 1024 * 1024))
            ),
            min_duration_seconds=float(
                os.environ.get("N019_MIN_DURATION_SECONDS", "1.0")
            ),
            max_duration_seconds=float(
                os.environ.get("N019_MAX_DURATION_SECONDS", "30.0")
            ),
            result_ttl_seconds=int(
                os.environ.get("N019_RESULT_TTL_SECONDS", "86400")
            ),
            target_seed=int(os.environ.get("N019_TARGET_SEED", "42")),
            public_base_url=_optional_url(
                os.environ.get("N019_PUBLIC_BASE_URL", "")
            ),
            vocoder_sha256=os.environ.get(
                "N019_VOCODER_SHA256",
                VOCODER_SHA256,
            ).lower(),
            codebook_sha256=os.environ.get(
                "N019_CODEBOOK_SHA256",
                CODEBOOK_SHA256,
            ).lower(),
            target_bank_sha256=os.environ.get(
                "N019_TARGET_BANK_SHA256",
                TARGET_BANK_SHA256,
            ).lower(),
            hubert_sha256=_optional_sha256(
                os.environ.get("N019_HUBERT_SHA256", "")
            ),
        )
        config.validate()
        return config

    def validate(self) -> None:
        if not self.method_id:
            raise ValueError("N019_SERVICE_METHOD_ID must not be empty")
        if self.device not in {"auto", "cuda", "cpu"}:
            raise ValueError("N019_DEVICE must be auto, cuda, or cpu")
        if self.max_upload_bytes <= 0:
            raise ValueError("N019_MAX_UPLOAD_BYTES must be positive")
        if not 0 < self.min_duration_seconds <= self.max_duration_seconds:
            raise ValueError("Invalid service duration limits")
        if self.result_ttl_seconds <= 0:
            raise ValueError("N019_RESULT_TTL_SECONDS must be positive")
        if self.target_seed < 0:
            raise ValueError("N019_TARGET_SEED must be non-negative")
        for label, value in (
            ("N019_VOCODER_SHA256", self.vocoder_sha256),
            ("N019_CODEBOOK_SHA256", self.codebook_sha256),
            ("N019_TARGET_BANK_SHA256", self.target_bank_sha256),
        ):
            if len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
                raise ValueError(f"{label} must be a lowercase SHA256 digest")
        if self.hubert_sha256 is not None:
            value = self.hubert_sha256
            if len(value) != 64 or any(
                char not in "0123456789abcdef" for char in value
            ):
                raise ValueError(
                    "N019_HUBERT_SHA256 must be a lowercase SHA256 digest"
                )


def _optional_url(value: str) -> str | None:
    stripped = value.strip().rstrip("/")
    if not stripped:
        return None
    if not stripped.startswith(("https://", "http://")):
        raise ValueError("N019_PUBLIC_BASE_URL must use http:// or https://")
    return stripped


def _optional_sha256(value: str) -> str | None:
    stripped = value.strip().lower()
    return stripped or None
