from __future__ import annotations

import math
import random
import wave
from pathlib import Path

import torch
from torch import Tensor
from torch.nn import functional as F
from torch.utils.data import Dataset

from .stft import normalize_energy, resample


def _files(root: str | Path) -> list[Path]:
    files = sorted(path for path in Path(root).rglob('*') if path.suffix.lower() in ('.flac', '.wav')
                   and path.is_file() and not path.name.startswith('.'))
    if not files:
        raise FileNotFoundError(f'No WAV/FLAC files in {root}')
    return files


def _read(path: Path, rate: int, seconds: float | None = None, offset: float = 0.0) -> Tensor:
    '''Seek before decoding so long noise recordings do not fill memory.'''
    try:
        import soundfile as sf
    except ImportError:
        if path.suffix.lower() != '.wav':
            raise ImportError('FLAC decoding requires soundfile') from None
        with wave.open(str(path), 'rb') as stream:
            if stream.getsampwidth() != 2:
                raise ValueError('Install soundfile for non-PCM16 audio')
            source = stream.getframerate()
            count = round(source * seconds) if seconds else stream.getnframes()
            stream.setpos(int(offset * max(0, stream.getnframes() - count)))
            data = bytearray(stream.readframes(count))
            audio = torch.frombuffer(data, dtype=torch.int16).view(-1, stream.getnchannels()).float() / 32768
    else:
        with sf.SoundFile(path) as stream:
            source = stream.samplerate
            count = round(source * seconds) if seconds else len(stream)
            stream.seek(int(offset * max(0, len(stream) - count)))
            audio = torch.from_numpy(stream.read(count, dtype='float32', always_2d=True))
    if not len(audio) or not torch.isfinite(audio).all():
        raise ValueError(f'Empty or nonfinite audio in {path}')
    return resample(audio.mean(-1), source, rate)


def load_bank(root: str | Path | None, rate: int = 48000, rir: bool = False,
              limit: int = 128, seed: int = 73) -> Tensor | None:
    if root is None:
        return None
    rng = random.Random(seed)
    files = _files(root)
    rng.shuffle(files)
    length = rate if rir else 2 * rate
    rows = []
    for path in files[:limit]:
        audio = _read(path, rate, length / rate, 0 if rir else rng.random())
        if audio.abs().max() > 0:
            if not rir:
                audio = audio.repeat(math.ceil(length / len(audio)))
            rows.append(F.pad(audio[:length], (0, max(0, length - len(audio)))))
    if not rows:
        raise ValueError(f'No usable audio in {root}')
    return torch.stack(rows)


class SpeechWatermarkDataset(Dataset[Tensor]):
    '''VCTK speaker directories or flat p225_001_mic1-style filenames.

    Tuple indices (file index, draw seed) allow exact replay with worker prefetch.
    Validation and test use fixed center excerpts. Short utterances are padded.
    '''

    def __init__(self, root: str | Path, split: str = 'train', seed: int = 73,
                 sample_rate: int = 48000, noise_root: str | Path | None = None,
                 rir_root: str | Path | None = None) -> None:
        files = _files(root)
        def speaker(path: Path) -> str:
            return path.stem.split('_')[0] if path.parent == Path(root) else path.parent.name

        speakers = sorted({speaker(path) for path in files})
        if len(speakers) < 3 or split not in ('train', 'val', 'test'):
            raise ValueError('Use train/val/test with at least three speakers')
        random.Random(seed).shuffle(speakers)
        held = max(1, round(len(speakers) * 0.1))
        groups = {'test': speakers[:held], 'val': speakers[held:2 * held], 'train': speakers[2 * held:]}
        self.speakers = frozenset(groups[split])
        self.files = [path for path in files if speaker(path) in self.speakers]
        self.rate = sample_rate
        self.train = split == 'train'
        self.noise_bank = load_bank(noise_root, sample_rate, seed=seed)
        self.rir_bank = load_bank(rir_root, sample_rate, rir=True, seed=seed)

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int | tuple[int, int]) -> Tensor:
        if isinstance(index, tuple):
            index, seed = index
            offset = random.Random(seed).random()
        else:
            offset = torch.rand(()).item() if self.train else 0.5
        audio = _read(self.files[index], self.rate, 2, offset)
        return F.pad(audio[:2 * self.rate], (0, max(0, 2 * self.rate - len(audio))))


class SyntheticSpeechDataset(Dataset[Tensor]):
    '''Deterministic voiced harmonics, three resonances and breath noise.'''

    def __init__(self, size: int = 1024, sample_rate: int = 48000, seconds: float = 2.0,
                 seed: int = 73) -> None:
        self.size, self.seed = size, seed
        self.time = torch.arange(round(seconds * sample_rate)) / sample_rate
        self.rate = sample_rate

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, index: int | tuple[int, int]) -> Tensor:
        if isinstance(index, tuple):
            index = index[0]
        if not 0 <= index < self.size:
            raise IndexError(index)
        rng = torch.Generator().manual_seed(self.seed + index)
        pitch, vibrato, vowel, rhythm = torch.rand(4, generator=rng)
        base = 95 + 145 * pitch
        time = self.time
        phase = 2 * math.pi * base * time + 0.8 * torch.sin(2 * math.pi * (3 + vibrato) * time)
        harmonics = torch.arange(1, 41).float()
        freq = base * harmonics
        weights = 1 / harmonics
        for center, width in [(400 + vowel * 400, 85), (1800 - vowel * 600, 140), (2700, 200)]:
            weights += 0.5 * torch.exp(-0.5 * ((freq - center) / width).square())
        voiced = weights @ torch.sin(harmonics[:, None] * phase)
        envelope = 0.1 + torch.sin(math.pi * (2 + 3 * rhythm) * time).square()
        breath = torch.randn(time.shape, generator=rng) * 0.025
        return normalize_energy((voiced + breath) * envelope)
