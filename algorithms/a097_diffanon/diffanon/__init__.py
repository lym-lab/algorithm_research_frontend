"""A paper-faithful, dependency-light DiffAnon reimplementation.

The package operates on SpeechTokenizer-like codec embeddings.  Codec, MPM,
speaker-encoder, and waveform I/O adapters are deliberately kept separate so
that the closed-source components can be replaced by compatible checkpoints.
"""

from .model import DiffAnon, DiffAnonConfig
from .diffusion import DiffusionSchedule, ddim_sample
from .codec import CodecConfig, SpeechCodec
from .mpm import MPMConfig, MaskedProsodyModel
from .speaker import SpeakerEncoder, SpeakerEncoderConfig
from .system import DiffAnonSystem
from .leakage import ProsodyLeakageProbe, ProsodyLeakageProbeConfig
from .dialogue import DialogueTimingController, DialogueTimingConfig, DialogueTurn

__all__ = [
    "DiffAnon", "DiffAnonConfig", "DiffusionSchedule", "ddim_sample",
    "CodecConfig", "SpeechCodec", "MPMConfig", "MaskedProsodyModel",
    "SpeakerEncoder", "SpeakerEncoderConfig", "DiffAnonSystem",
    "ProsodyLeakageProbe", "ProsodyLeakageProbeConfig",
    "DialogueTimingController", "DialogueTimingConfig", "DialogueTurn",
]
