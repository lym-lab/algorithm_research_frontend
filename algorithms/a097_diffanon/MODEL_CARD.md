# Model Card

## Model overview

DiffAnon-Extended is a collection of experimental components for controllable voice anonymization:

- residual-vector-quantized waveform codec;
- masked prosody encoder;
- speaker encoder and pseudo-speaker pool;
- conditional x0-prediction diffusion model;
- optional phone/word, leakage-gating, and dialogue-context conditions.

The included checkpoints are small CPU-oriented models trained on deterministic synthetic, speech-like signals. They are provided to reproduce interfaces and demonstrations.

## Intended uses

- course-project demonstration;
- reproducibility and software-path testing;
- research prototyping for controllable prosody anonymization;
- development of ASV/ASR and attribution evaluation pipelines.

## Out-of-scope uses

- claiming that a person is de-identified solely from the bundled demo output;
- deployment in high-stakes privacy, legal, medical, or biometric systems without independent evaluation;
- impersonation, deceptive voice cloning, or processing recordings without appropriate consent.

## Training data

The bundled data are generated programmatically at 16 kHz from harmonic/formant vowel synthesis, filtered-noise consonants, speaker-specific F0/formant/spectral parameters, and controlled pauses. They do not contain recordings of real people.

## Evaluation

The saved diagnostics verify the implementation and conditioning paths. The local speaker encoder is also used to provide generation conditions, so its cosine scores are not an independent privacy attack. The leakage probe is a deliberately interpretable diagnostic, not a universal attacker.

Natural-speech evaluation should report independent ASV EER or linkability, ASR WER, speech quality, prosody/emotion utility, and cross-session dialogue attacks.

## Ethical considerations

Voice anonymization can protect speakers, but transformed speech may still contain identity cues in content, background, language, accent, prosody, or conversational behavior. Users should obtain permission for recordings, protect metadata, and evaluate against attackers not used by the anonymization controller.

