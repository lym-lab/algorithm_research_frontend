"""End-to-end waveform-to-waveform DiffAnon system."""

from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .codec import SpeechCodec
from .alignment import canonicalize_word_timing, warp_frames_to_canonical
from .diffusion import DiffusionSchedule, ddim_sample
from .model import DiffAnon
from .mpm import MaskedProsodyModel
from .speaker import SpeakerEncoder


def align_frames(x: Tensor, frames: int) -> Tensor:
    if x.shape[1] == frames:
        return x
    return F.interpolate(x.transpose(1, 2), size=frames, mode="linear",
                         align_corners=False).transpose(1, 2)


class DiffAnonSystem(nn.Module):
    """Compose codec, MPM, speaker encoder, diffusion model and codec decoder."""

    def __init__(self, codec: SpeechCodec, mpm: MaskedProsodyModel,
                 speaker_encoder: SpeakerEncoder, diffusion: DiffAnon):
        super().__init__()
        if codec.cfg.embedding_dim != diffusion.cfg.embedding_dim:
            raise ValueError("codec and diffusion embedding dimensions differ")
        if mpm.cfg.hidden_dim != diffusion.cfg.prosody_dim:
            raise ValueError("MPM and diffusion prosody dimensions differ")
        if speaker_encoder.cfg.embedding_dim != diffusion.cfg.speaker_dim:
            raise ValueError("speaker encoder and diffusion speaker dimensions differ")
        self.codec = codec
        self.mpm = mpm
        self.speaker_encoder = speaker_encoder
        self.diffusion = diffusion
        self.schedule = DiffusionSchedule(
            diffusion.cfg.diffusion_steps, diffusion.cfg.beta_start, diffusion.cfg.beta_end
        )

    @torch.no_grad()
    def extract(self, waveform: Tensor) -> dict[str, Tensor | int]:
        encoded = self.codec.encode(waveform)
        semantic = encoded["semantic"]
        assert isinstance(semantic, Tensor)
        prosody = align_frames(self.mpm.encode_waveform(waveform), semantic.shape[1])
        speaker = self.speaker_encoder(waveform)
        return {**encoded, "prosody": prosody, "speaker": speaker}

    @torch.no_grad()
    def anonymize(
        self,
        source: Tensor,
        pseudo_reference: Optional[Tensor] = None,
        pseudo_speaker: Optional[Tensor] = None,
        *,
        prosody_guidance: Optional[float] = 1.0,
        speaker_guidance: Optional[float] = None,
        within_guidance: Optional[float] = None,
        rhythm_guidance: Optional[float] = None,
        rhythm: Optional[Tensor] = None,
        phone_ids: Optional[Tensor] = None,
        word_position: Optional[Tensor] = None,
        word_boundary: Optional[Tensor] = None,
        word_ids: Optional[Tensor] = None,
        alignment: Optional[dict] = None,
        ssl: Optional[Tensor] = None,
        dialogue_context: Optional[Tensor] = None,
        prosody_gate: Optional[Tensor] = None,
        rhythm_gate: Optional[Tensor] = None,
        steps: int = 100,
        generator: Optional[torch.Generator] = None,
    ) -> Tensor:
        """Anonymize source speech using a reference or pooled pseudo-speaker."""
        source_was_1d = source.ndim == 1
        if source_was_1d:
            source = source[None]
        if alignment is not None and source.shape[0] != 1:
            raise ValueError("one aligned utterance is supported per anonymization call")
        encoded = self.codec.encode(source)
        semantic = encoded["semantic"]
        assert isinstance(semantic, Tensor)
        canonical_alignment = None
        duration = source.shape[-1] / self.codec.cfg.sample_rate
        if alignment is not None:
            canonical_alignment = canonicalize_word_timing(alignment, duration)
            semantic = warp_frames_to_canonical(
                semantic[0], alignment, canonical_alignment, duration,
            )[None]
        prosody = align_frames(self.mpm.encode_waveform(source), semantic.shape[1])
        if alignment is not None and canonical_alignment is not None:
            prosody = warp_frames_to_canonical(
                prosody[0], alignment, canonical_alignment, duration,
            )[None]
        if word_ids is not None:
            if word_ids.ndim == 1:
                word_ids = word_ids[None]
            if word_ids.shape != semantic.shape[:2]:
                raise ValueError("word_ids must align to codec frames")
            localized = prosody.clone()
            for batch_index in range(prosody.shape[0]):
                localized[batch_index, word_ids[batch_index] == 0] = 0
                for wid in torch.unique(word_ids[batch_index]):
                    if int(wid) == 0:
                        continue
                    mask = word_ids[batch_index] == wid
                    localized[batch_index, mask] -= prosody[batch_index, mask].mean(
                        dim=0, keepdim=True
                    )
            prosody = localized
        if prosody_gate is not None:
            if prosody_gate.ndim == 1:
                prosody_gate = prosody_gate[None]
            if prosody_gate.shape != semantic.shape[:2]:
                raise ValueError("prosody_gate must align with source semantic frames")
            prosody = prosody * prosody_gate.to(prosody)[..., None]
        if rhythm_gate is not None:
            if rhythm is None:
                raise ValueError("rhythm_gate was provided without rhythm features")
            if rhythm_gate.ndim == 2:
                rhythm_gate = rhythm_gate[None]
            if rhythm_gate.shape != (*semantic.shape[:2], 2) or rhythm.shape[-1] < 2:
                raise ValueError("rhythm_gate must be [B,T,2] and rhythm must have >=2 channels")
            rhythm = rhythm.clone()
            rhythm[..., :2] *= rhythm_gate.to(rhythm)
        if pseudo_speaker is None:
            if pseudo_reference is None:
                raise ValueError("provide pseudo_reference or pseudo_speaker")
            if pseudo_reference.ndim == 1:
                pseudo_reference = pseudo_reference[None]
            pseudo_speaker = self.speaker_encoder(pseudo_reference)
        if pseudo_speaker.ndim == 1:
            pseudo_speaker = pseudo_speaker[None]
        if pseudo_speaker.shape[0] == 1 and source.shape[0] > 1:
            pseudo_speaker = pseudo_speaker.expand(source.shape[0], -1)
        full = ddim_sample(
            self.diffusion, self.schedule, semantic, prosody, pseudo_speaker,
            steps=steps, prosody_guidance=prosody_guidance,
            speaker_guidance=speaker_guidance, within_guidance=within_guidance,
            rhythm_guidance=rhythm_guidance, rhythm=rhythm, phone_ids=phone_ids,
            word_position=word_position, word_boundary=word_boundary, ssl=ssl,
            dialogue_context=dialogue_context,
            generator=generator,
        )
        waveform = self.codec.decode(full, int(encoded["length"]))
        return waveform[0] if source_was_1d else waveform
