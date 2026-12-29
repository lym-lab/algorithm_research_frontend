# DiffAnon-Extended

An independent course-project reproduction of **DiffAnon: Diffusion-based Prosody Control for Voice Anonymization**, extended with:

1. phone/word-level linguistic and prosodic disentanglement;
2. interpretable prosody-leakage attribution and risk gating;
3. long-form and dialogue-aware anonymization.

The repository contains the complete source code, a deterministic synthetic experiment bundle, demo checkpoints and WAV files, JSON diagnostics, a Chinese project report, and a 13-slide defense deck.

## Quick start

```bash
python -m venv .venv
# Activate the environment, then:
python -m pip install -e .
python tools/verify_repository.py
python smoke_test.py
```

Re-run the CPU-friendly synthetic experiment from an empty output directory:

```bash
python run_synthetic_experiment.py --output work/synthetic_run_repro
```

Re-evaluate the bundled demo weights:

```bash
python evaluate_synthetic_run.py --root synthetic_demo --steps 32 --seed 23
```

## Main components

- trainable RVQ waveform codec with Q1 semantic and Q1:8 target embeddings;
- masked contextual prosody encoder;
- utterance-level speaker encoder and pseudo-speaker averaging;
- x0-prediction conditional diffusion with DDIM and CFG;
- phone IDs, word position/boundary, within-word prosody, cross-word rhythm, and optional local HuBERT/wav2vec 2.0 features;
- prosody-only speaker attack, integrated gradients, high-risk spans, and soft conditioning gates;
- stable dialogue pseudonyms, bounded chunking, response-gap/turn-duration normalization, and an optional 8-D de-identified dialogue condition.

See the [Chinese README](README.md), [project report](docs/PROJECT_REPORT.md), and [demo guide](docs/DEMO_GUIDE.md) for details.

## Scope

The bundled data are deterministic, speech-like synthetic signals. They validate the implementation and control mechanisms but are not a substitute for independent ASV/ASR evaluation on natural speech.

## References

- [DiffAnon paper](https://arxiv.org/abs/2604.26281)
- [Official author repository](https://github.com/rsmlgen/diffanon)

## License

The repository code is released under the [MIT License](LICENSE). Third-party papers, models, and datasets retain their own licenses.

