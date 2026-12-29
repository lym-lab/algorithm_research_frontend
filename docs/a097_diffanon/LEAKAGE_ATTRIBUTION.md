# Prosody leakage attribution extension

This extension adds an auditable, prosody-only speaker attack to the existing
phone/word hierarchy. It answers two different questions:

1. Which F0, energy, pause, or word-rhythm pattern supported the attacker's
   speaker decision, and at which time span?
2. How can high-attribution parts of the DiffAnon prosody conditions be
   attenuated while leaving low-risk expression and linguistic structure in
   place?

It is a course-project implementation and experimental research scaffold, not
a certified anonymization mechanism. Attribution describes the trained probe,
not every possible attacker.

## Data flow

The waveform front end extracts raw log-F0, log-energy, and V/UV at the MPM
frame rate. It deliberately keeps absolute log-F0 for leakage analysis; the
existing normalized MPM observations are unchanged. The raw values are mapped
to 12 named channels:

| Group | Pattern channels |
|---|---|
| F0 | level, first difference, curvature, local range |
| Energy | utterance-normalized level, first difference |
| Activity | voiced, pause, pause onset, pause run length |
| Word rhythm | relative word duration, preceding pause |

F0 is represented in octaves relative to 160 Hz. Acoustic pauses require both
an unvoiced decision and low log-energy. Word rhythm is optional and comes
from aligned word intervals; its two channels are zero when no alignment is
provided.

`ProsodyLeakageProbe` is a temporal convolutional classifier with masked
mean/standard-deviation pooling. Its input is restricted to the channels
above, so codec timbre, HuBERT content, and the DiffAnon speaker embedding
cannot silently become attack features.

## Attribution contract

`attribute_speaker` supports:

- integrated gradients from a zero/neutral pattern baseline;
- gradient times input;
- either a supplied true speaker target or the probe's predicted speaker.

Inference defaults to the predicted speaker. This is important operationally:
the risk controller does not need a source identity label. Attribution returns
a signed `[frames, patterns]` tensor. Absolute attribution is robustly scaled
by its per-utterance 95th percentile to create a `[0,1]` risk tensor. The JSON
analyzer reports pattern shares and contiguous high-risk time spans; optional
NPZ profiles preserve signed attribution, normalized risk, and both gates.

## Controller mapping

The risk controller never edits phone IDs, word boundaries, word position, or
phrase position.

- F0 and energy pattern risk controls a scalar gate broadcast across the MPM
  latent channels at the same frames.
- `word_duration` risk controls rhythm channel 0.
- acoustic/word pause risk controls rhythm channel 1.
- rhythm channel 2 (phrase position) is always unchanged.
- `--preserve-pattern NAME` zeros a named pattern's contribution before gates
  are built.

For normalized risk `r`, threshold `t`, and strength `s`, the soft gate is:

```text
gate = 1 - s * clamp((r - t) / (1 - t), 0, 1)
```

Thus risk at or below the threshold is preserved exactly. Increasing risk is
attenuated continuously; no feature is amplified. `strength=0` is a no-op.

When word hierarchy is active, attribution is computed on the source time
axis, then its gates are interpolated to codec frames and warped to the same
canonical word schedule as Q1/Q1:8/MPM. This prevents a gate/alignment mismatch.

## Reproducibility and compatibility

Risk-gated feature caches store `leakage_id`, a SHA-256 identity over the probe
checkpoint and the attribution/gate configuration. `train.py` copies this ID
to the diffusion checkpoint. Cached inference rejects an input/checkpoint
mismatch. Waveform inference also requires a matching probe/config when the
diffusion checkpoint was trained from gated caches. Legacy caches and legacy
checkpoints both use an empty ID and remain compatible.

Main entry points:

- `train_leakage_probe.py`: train and validate the attack probe;
- `analyze_prosody_leakage.py`: emit JSON attribution and optional NPZ risk
  profiles;
- `extract_features.py --leakage-probe ...`: build risk-gated training caches;
- `anonymize_wav.py --leakage-probe ...`: apply utterance-specific gates before
  diffusion sampling and optionally write a JSON report.

## Local synthetic verification

The checked run, with curated outputs under `examples/leakage`, used 48 train
and 16 held-out toy utterances from four deterministic synthetic speakers. The probe reached
100% held-out accuracy, compared with a 25% random baseline. This is expected
because the generator deliberately assigns speaker-specific pitch and pause
statistics. Integrated-gradients aggregation ranked `f0_level` first and also
identified energy dynamics, voicing, and preceding pause.

Across the 48 generated training caches, MPM prosody changed, 22 utterances
received nonzero duration/pause-rhythm attenuation, and phrase position was
bitwise unchanged. A one-step diffusion training check, cached inference, and
WAV-to-WAV gated inference completed successfully. These results verify the
plumbing and intended intervention only; toy accuracy must not be cited as a
natural-speech privacy result.

## Recommended real-data evaluation

Use speaker-disjoint or utterance-disjoint held-out data and report at least:

- probe accuracy/UAR and calibration before and after anonymization;
- an independent ASV attack (EER or linkability), not only this controller's
  own probe;
- ASR intelligibility (WER);
- F0/energy contour preservation and pause/duration error;
- subjective or objective quality;
- a threshold/strength Pareto curve and attribution stability across seeds.

Train the probe on original speech, but evaluate both the probe and an
independent attack on generated audio. Avoid choosing the risk threshold from
the final test set. A strong probe that fails to generalize should not control
the anonymizer.
