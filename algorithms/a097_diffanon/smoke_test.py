"""Small deterministic end-to-end check for the DiffAnon reproduction.

This intentionally uses reduced dimensions so it can run on CPU. It checks
the contracts between codec, MPM, speaker encoder, diffusion sampler, WAV I/O,
and the metric helpers; it is not a quality benchmark.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile

import torch

from diffanon.audio import load_wav, save_wav
from diffanon.audio import raw_prosody_observations
from diffanon.alignment import (canonicalize_word_timing, center_prosody_within_words,
                                frame_alignment_features, scale_alignment_timing,
                                warp_frames_to_canonical)
from diffanon.codec import CodecConfig, SpeechCodec
from diffanon.diffusion import ddim_sample, diffusion_loss
from diffanon.dialogue import (DIALOGUE_CONTEXT_ID, DIALOGUE_CONTEXT_NAMES,
                               DialogueTimingController, DialogueTurn, chunk_ranges,
                               dialogue_timing_report, pitch_preserving_time_stretch)
from diffanon.metrics import (equal_error_rate, pearson_f0_correlation,
                              unweighted_average_recall, word_error_rate)
from diffanon.leakage import (PATTERN_NAMES, ProsodyLeakageProbe,
                              ProsodyLeakageProbeConfig, apply_leakage_gates,
                              attribute_speaker, build_leakage_gates,
                              interpretable_prosody_patterns)
from diffanon.model import DiffAnon, DiffAnonConfig
from diffanon.mpm import MPMConfig, MaskedProsodyModel
from diffanon.speaker import SpeakerEncoder, SpeakerEncoderConfig
from diffanon.system import DiffAnonSystem


def main() -> None:
    torch.manual_seed(0)
    codec = SpeechCodec(CodecConfig(hidden_dim=8, embedding_dim=16,
                                    num_codebooks=2, codebook_size=8))
    mpm = MaskedProsodyModel(MPMConfig(hidden_dim=16, layers=1, heads=4,
                                       hop_length=80, frame_length=160))
    speaker = SpeakerEncoder(SpeakerEncoderConfig(hidden_dim=16, layers=1,
                                                   embedding_dim=16))
    diffusion = DiffAnon(DiffAnonConfig(
        embedding_dim=16, prosody_dim=16, speaker_dim=16,
        channels=16, blocks=2, diffusion_steps=12,
    ))
    system = DiffAnonSystem(codec, mpm, speaker, diffusion).eval()
    time = torch.arange(1600, dtype=torch.float32) / 16_000
    source = (0.2 * torch.sin(2 * math.pi * 220 * time))[None]
    reference = (0.2 * torch.sin(2 * math.pi * 330 * time))[None]

    dialogue_turns = [
        DialogueTurn(0.0, 0.8, "a", text="one"),
        DialogueTurn(1.6, 2.8, "b", text="two three"),
        DialogueTurn(2.9, 3.7, "a", text="four"),
        DialogueTurn(4.6, 5.8, "b", text="five six"),
    ]
    controlled = DialogueTimingController().plan(dialogue_turns)
    timing_report = dialogue_timing_report(controlled)
    assert len(controlled) == 4 and controlled[0].context.shape == (len(DIALOGUE_CONTEXT_NAMES),)
    assert timing_report["target_gap_dispersion"] <= timing_report["source_gap_dispersion"]
    stretched = pitch_preserving_time_stretch(source[0], 2000)
    assert stretched.shape == (2000,) and torch.isfinite(stretched).all()
    chunks = chunk_ranges(torch.ones(40), 10, 1.0,
                          preferred_boundaries=[0.8, 1.8, 2.8, 3.8])
    assert chunks == [(0, 8), (8, 18), (18, 28), (28, 38), (38, 40)]
    assert max(end - start for start, end in chunks) <= 10

    raw_observations = raw_prosody_observations(source, hop_length=160, frame_length=320)
    patterns = interpretable_prosody_patterns(raw_observations)
    assert patterns.shape == (1, raw_observations.shape[1], len(PATTERN_NAMES))
    assert torch.isfinite(patterns).all()
    probe = ProsodyLeakageProbe(ProsodyLeakageProbeConfig(
        hidden_dim=8, layers=1, num_speakers=2, dropout=0.0,
    )).eval()
    probe_attr, probe_target, probe_logits = attribute_speaker(
        probe, patterns, method="integrated_gradients", steps=3,
    )
    assert probe_attr.shape == patterns.shape and probe_target.shape == (1,)
    assert probe_logits.shape == (1, 2) and torch.isfinite(probe_attr).all()
    synthetic_attr = torch.zeros(1, 8, len(PATTERN_NAMES))
    synthetic_attr[:, :4, PATTERN_NAMES.index("f0_slope")] = 1.0
    synthetic_attr[:, 4:, PATTERN_NAMES.index("pause_onset")] = 1.0
    prosody_gate, rhythm_gate, risks = build_leakage_gates(
        synthetic_attr, threshold=0.5, strength=1.0,
    )
    assert prosody_gate.shape == (1, 8) and rhythm_gate.shape == (1, 8, 2)
    assert torch.all(prosody_gate[:, :4] < 1.0) and torch.all(prosody_gate[:, 4:] == 1.0)
    assert torch.all(rhythm_gate[:, 4:, 1] < 1.0)
    assert torch.all(rhythm_gate[:, :, 0] == 1.0)
    gated_prosody, gated_rhythm = apply_leakage_gates(
        torch.ones(1, 8, 4), torch.ones(1, 8, 3), prosody_gate, rhythm_gate,
    )
    assert gated_rhythm is not None and gated_prosody.shape == (1, 8, 4)
    assert torch.all(gated_prosody[:, :4] < 1.0) and torch.all(gated_prosody[:, 4:] == 1.0)
    assert torch.all(gated_rhythm[..., 2] == 1.0)  # phrase position is always preserved
    assert torch.isfinite(risks).all()

    with torch.no_grad():
        extracted = system.extract(source)
        target = extracted["full"]
        semantic = extracted["semantic"]
        prosody = extracted["prosody"]
        speaker_embedding = extracted["speaker"]
        assert target.shape == semantic.shape
        assert prosody.shape[:2] == target.shape[:2]
        assert speaker_embedding.shape == (1, 16)
        loss = diffusion_loss(diffusion, system.schedule, target, semantic,
                              prosody, speaker_embedding)
        generator_a = torch.Generator().manual_seed(123)
        generator_b = torch.Generator().manual_seed(123)
        out_a = system.anonymize(source, pseudo_reference=reference, steps=4,
                                  generator=generator_a)
        out_b = system.anonymize(source, pseudo_reference=reference, steps=4,
                                  generator=generator_b)
        assert out_a.shape == source.shape
        assert torch.isfinite(out_a).all() and torch.allclose(out_a, out_b)
        direct = ddim_sample(
            diffusion, system.schedule, semantic, prosody, speaker_embedding,
            steps=4, generator=torch.Generator().manual_seed(123),
        )
        assert direct.shape == target.shape

        # Exercise the optional phone/word/rhythm/SSL condition path and its
        # independent CFG axes without changing the legacy checkpoint path.
        hierarchical = DiffAnon(DiffAnonConfig(
            embedding_dim=16, prosody_dim=16, speaker_dim=16,
            rhythm_dim=3, phone_vocab_size=6, ssl_dim=8,
            dialogue_context_dim=len(DIALOGUE_CONTEXT_NAMES),
            dialogue_context_id=DIALOGUE_CONTEXT_ID,
            channels=16, blocks=2, diffusion_steps=12,
        )).eval()
        rhythm = torch.randn(1, target.shape[1], 3)
        phone_ids = torch.randint(0, 6, (1, target.shape[1]))
        word_position = torch.rand(1, target.shape[1])
        word_boundary = torch.zeros_like(word_position)
        ssl = torch.randn(1, target.shape[1], 8)
        dialogue_context = torch.randn(1, target.shape[1], len(DIALOGUE_CONTEXT_NAMES))
        hierarchy_loss = diffusion_loss(
            hierarchical, system.schedule, target, semantic, prosody,
            speaker_embedding, rhythm=rhythm, phone_ids=phone_ids,
            word_position=word_position, word_boundary=word_boundary, ssl=ssl,
            dialogue_context=dialogue_context,
        )
        within_only = ddim_sample(
            hierarchical, system.schedule, semantic, prosody, speaker_embedding,
            steps=3, prosody_guidance=None, within_guidance=1.0, rhythm_guidance=0.0,
            phone_ids=phone_ids, word_position=word_position,
            word_boundary=word_boundary, ssl=ssl,
            dialogue_context=dialogue_context,
            generator=torch.Generator().manual_seed(77),
        )
        rhythm_only = ddim_sample(
            hierarchical, system.schedule, semantic, prosody, speaker_embedding,
            rhythm=rhythm, steps=3, prosody_guidance=None,
            within_guidance=0.0, rhythm_guidance=1.0,
            phone_ids=phone_ids, word_position=word_position,
            word_boundary=word_boundary, ssl=ssl,
            dialogue_context=dialogue_context,
            generator=torch.Generator().manual_seed(77),
        )
        assert torch.isfinite(hierarchy_loss) and torch.isfinite(within_only).all()
        assert torch.isfinite(rhythm_only).all() and within_only.shape == target.shape
        alignment = {
            "phones": [
                {"label": "m", "start": 0.0, "end": 0.2, "word_id": 0},
                {"label": "aa", "start": 0.2, "end": 0.5, "word_id": 0},
                {"label": "s", "start": 0.6, "end": 0.8, "word_id": 1},
            ],
            "words": [
                {"start": 0.0, "end": 0.5, "text": "maa"},
                {"start": 0.6, "end": 0.8, "text": "s"},
            ],
        }
        aligned = frame_alignment_features(alignment, 10, 1.0, {"m": 1, "aa": 2, "s": 3})
        assert aligned["phone_ids"].shape == (10,)
        assert aligned["rhythm"].shape == (10, 3)
        scaled_alignment = scale_alignment_timing(alignment, 0.75)
        scaled_features = frame_alignment_features(
            scaled_alignment, 8, 0.75, {"m": 1, "aa": 2, "s": 3},
        )
        assert scaled_features["phone_ids"].shape == (8,)
        assert alignment["words"][1]["end"] == 0.8
        canonical = canonicalize_word_timing(alignment, 1.0)
        canonical_durations = [word["end"] - word["start"] for word in canonical["words"]]
        assert abs(canonical_durations[0] - canonical_durations[1]) < 1e-6
        warped = warp_frames_to_canonical(torch.randn(10, 5), alignment, canonical, 1.0)
        assert warped.shape == (10, 5) and torch.isfinite(warped).all()
        canonical_features = frame_alignment_features(canonical, 10, 1.0,
                                                       {"m": 1, "aa": 2, "s": 3})
        assert canonical_features["rhythm"].shape == (10, 3)
        localized = center_prosody_within_words(torch.randn(10, 4).numpy(), aligned["word_ids"])
        assert localized.shape == (10, 4)

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "roundtrip.wav"
        save_wav(path, out_a[0], 16_000)
        roundtrip = load_wav(path, 16_000)
        assert roundtrip.shape == out_a[0].shape

    assert 0 <= equal_error_rate(torch.tensor([0.9, 0.8, 0.2, 0.1]).numpy(),
                                 torch.tensor([1, 1, 0, 0]).numpy()) <= 100
    assert word_error_rate("one two", "one three") == 50.0
    assert unweighted_average_recall(torch.tensor([0, 0, 1, 1]).numpy(),
                                     torch.tensor([0, 1, 1, 1]).numpy()) == 75.0
    assert pearson_f0_correlation(torch.tensor([100., 120., 140.]).numpy(),
                                  torch.tensor([200., 240., 280.]).numpy()) > 99.9
    print(json.dumps({"status": "ok", "codec_frames": int(target.shape[1]),
                      "loss": float(loss), "hierarchy_loss": float(hierarchy_loss),
                      "waveform_samples": int(out_a.shape[-1])}))


if __name__ == "__main__":
    main()
