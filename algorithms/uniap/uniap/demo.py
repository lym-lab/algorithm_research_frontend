"""Small inference-only service layer for the course demonstration UI."""

from dataclasses import dataclass
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import uuid

import numpy as np
import soundfile as sf
import torch

from .data import read_wave
from .model import AcousticModel
from .protocol import file_hash, load_checkpoint, metrics
from .torch_uap import perturb_batch


CHECKPOINT_SPECS = (
    ("Base · seed 0", "outputs/base/seed0/last.pt"),
    ("Base · seed 1", "outputs/approved-plan/base/seed1/last.pt"),
    ("Base · seed 2", "outputs/approved-plan/base/seed2/last.pt"),
    ("No prepend · seed 0", "outputs/approved-plan/no_prepend/seed0/last.pt"),
    ("No prepend · seed 1", "outputs/approved-plan/no_prepend/seed1/last.pt"),
    ("No prepend · seed 2", "outputs/approved-plan/no_prepend/seed2/last.pt"),
    ("No shift · seed 0", "outputs/approved-plan/no_shift/seed0/last.pt"),
    ("No shift · seed 1", "outputs/approved-plan/no_shift/seed1/last.pt"),
    ("No shift · seed 2", "outputs/approved-plan/no_shift/seed2/last.pt"),
    ("Audio length · seed 0", "outputs/approved-plan/audio_length/seed0/last.pt"),
)


@dataclass(frozen=True)
class DemoResult:
    checkpoint: str
    clean_text: str
    attacked_text: str
    clean_audio: str
    attacked_audio: str
    metrics: dict


def discover_checkpoints(results_root):
    """Return display names and existing checkpoint paths in a stable order."""
    root = Path(results_root)
    return {label: root / relative for label, relative in CHECKPOINT_SPECS
            if (root / relative).is_file()}


def prepare_signals(wave, chunk, config, offset_seed=1):
    """Apply the saved checkpoint protocol and return clean/noisy 1-D tensors."""
    if wave.ndim != 1 or wave.numel() == 0 or chunk.ndim != 1 or chunk.numel() == 0:
        raise ValueError("语音和扰动必须是一维非空波形")
    if not bool(torch.isfinite(wave).all()) or not bool(torch.isfinite(chunk).all()):
        raise ValueError("语音或扰动包含非有限值")

    structure = config.get("structure", "chunk")
    eval_chunk = chunk
    zero_pad = 0
    if structure == "audio-length":
        if not config.get("no_prepend") or not config.get("no_random_shift"):
            raise ValueError("audio-length 检查点的协议字段不一致")
        if wave.numel() > chunk.numel():
            zero_pad = wave.numel() - chunk.numel()
            eval_chunk = torch.nn.functional.pad(chunk, (0, zero_pad))
        offset = 0
    elif structure == "chunk":
        if config.get("no_random_shift"):
            offset = 0
        else:
            generator = torch.Generator().manual_seed(offset_seed)
            offset = int(torch.randint(chunk.numel(), (1,), generator=generator).item())
    else:
        raise ValueError("不支持的扰动结构：" + str(structure))

    clean, noisy, lengths = perturb_batch(
        [wave], eval_chunk, [offset], not config.get("no_prepend", False)
    )
    length = int(lengths[0].item())
    return clean[0, :length], noisy[0, :length], offset, zero_pad


def tensor_snr_db(clean, noisy):
    if clean.shape != noisy.shape or clean.numel() == 0:
        raise ValueError("SNR 需要等长非空波形")
    signal = clean.double().square().sum()
    noise = (noisy.double() - clean.double()).square().sum()
    if signal.item() == 0:
        raise ValueError("输入语音能量为零")
    return math.inf if noise.item() == 0 else float(10 * torch.log10(signal / noise).item())


class DemoEngine:
    """Lazily load DeepSpeech and run one reproducible demonstration request."""

    def __init__(self, project_root=None, results_root=None, device=None, max_seconds=30):
        self.project_root = Path(project_root or Path(__file__).resolve().parents[1]).resolve()
        self.results_root = Path(
            results_root or os.environ.get("UNIAP_RESULTS_ROOT", self.project_root)
        ).resolve()
        requested = device or os.environ.get("UNIAP_DEVICE")
        self.device = requested or ("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            raise ValueError("已指定 CUDA，但当前 PyTorch 无法访问 GPU")
        self.max_samples = int(max_seconds * 16000)
        self.model_path = Path(
            os.environ.get("UNIAP_MODEL", self.project_root / "models/deepspeech093.npz")
        ).resolve()
        self.alphabet_path = Path(
            os.environ.get("UNIAP_ALPHABET", self.project_root / "configs/alphabet093.json")
        ).resolve()
        self.output_dir = self.project_root / "outputs/demo"
        self.checkpoints = discover_checkpoints(self.results_root)
        self._acoustic_model = None
        self._model_hash = None
        self._alphabet_hash = None

    def _load_model(self):
        if self._acoustic_model is None:
            if not self.model_path.is_file():
                raise FileNotFoundError("缺少模型权重：" + str(self.model_path))
            if not self.alphabet_path.is_file():
                raise FileNotFoundError("缺少字母表：" + str(self.alphabet_path))
            self._model_hash = file_hash(self.model_path)
            self._alphabet_hash = file_hash(self.alphabet_path)
            self._acoustic_model = AcousticModel(
                self.model_path,
                self.alphabet_path,
                device=self.device,
                input_scale="pcm16",
                backend="deepspeech",
                decoder="greedy",
            )
        return self._acoustic_model

    def _write_audio(self, signal, name, directory):
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / name
        values = (signal.detach().cpu().numpy() / 32768.0).astype(np.float32)
        sf.write(str(path), values, 16000, subtype="FLOAT")
        return str(path)

    def run(self, audio_path, checkpoint_label, reference="", *, output_dir=None):
        if not audio_path:
            raise ValueError("请先上传或录制一段语音")
        if checkpoint_label not in self.checkpoints:
            raise ValueError("所选检查点不存在，请检查 UNIAP_RESULTS_ROOT")

        wave = read_wave(audio_path, self.device)
        if wave.numel() < 512:
            raise ValueError("录音太短，至少需要 512 个采样点（32 毫秒）")
        if wave.numel() > self.max_samples:
            raise ValueError(f"语音过长：最多支持 {self.max_samples / 16000:.0f} 秒")

        checkpoint_path = self.checkpoints[checkpoint_label]
        checkpoint = load_checkpoint(checkpoint_path, "cpu")
        config = checkpoint["config"]
        model = self._load_model()
        if config.get("model_sha256") != self._model_hash:
            raise ValueError("检查点与 DeepSpeech 权重哈希不一致")
        if config.get("alphabet_sha256") != self._alphabet_hash:
            raise ValueError("检查点与字母表哈希不一致")

        chunk = checkpoint["chunk_pcm16"].to(self.device)
        clean, attacked, offset, zero_pad = prepare_signals(wave, chunk, config)
        batch = torch.stack((clean, attacked))
        lengths = torch.tensor([clean.numel(), attacked.numel()], device=self.device)
        clean_text, attacked_text = model.transcribe(batch, lengths)

        disturbance = attacked - clean
        snr = tensor_snr_db(clean, attacked)
        peak = float(attacked.abs().max().item())
        overflow = int(((attacked < -32768) | (attacked > 32767)).sum().item())
        reference = (reference or "").strip()
        clean_scores = metrics(reference, clean_text) if reference else None
        attacked_scores = metrics(reference, attacked_text) if reference else None

        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:8]
        directory = output_dir or self.output_dir
        clean_file = self._write_audio(clean, run_id + "-clean.wav", directory)
        attacked_file = self._write_audio(attacked, run_id + "-attacked.wav", directory)
        prefix_samples = clean.numel() - wave.numel()
        result_metrics = {
            "SNR (dB)": round(snr, 3) if math.isfinite(snr) else "∞",
            "扰动平均绝对幅度 (PCM)": round(float(disturbance.abs().mean().item()), 3),
            "攻击音频峰值 (PCM)": round(peak, 3),
            "超出 PCM16 范围的采样点": overflow,
            "偏移量 (samples)": offset,
            "静音前缀 (s)": round(prefix_samples / 16000, 3),
            "UAP 尾部补零 (samples)": zero_pad,
            "输入时长 (s)": round(wave.numel() / 16000, 3),
            "协议输出时长 (s)": round(clean.numel() / 16000, 3),
            "设备": self.device,
        }
        if clean_scores is not None:
            result_metrics.update({
                "基线 CER": round(clean_scores["cer"], 4),
                "攻击后 CER": round(attacked_scores["cer"], 4),
                "基线 WER": round(clean_scores["word_edits"] / clean_scores["reference_words"], 4),
                "攻击后 WER": round(attacked_scores["word_edits"] / attacked_scores["reference_words"], 4),
                "攻击成功 (CER > 0.5)": attacked_scores["cer"] > 0.5,
            })

        return DemoResult(
            checkpoint=checkpoint_label,
            clean_text=clean_text,
            attacked_text=attacked_text,
            clean_audio=clean_file,
            attacked_audio=attacked_file,
            metrics=result_metrics,
        )
