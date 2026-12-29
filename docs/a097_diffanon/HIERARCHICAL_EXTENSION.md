# Phone/word hierarchy extension

This extends the experimental DiffAnon reproduction with aligned phone and
word structure, a separate cross-word rhythm condition, optional local
wav2vec2/HuBERT features, and canonicalized timing. It is a research prototype,
not a validated voice-anonymization system.

## What changed

- `generate_synthetic_corpus.py` now emits exact phone/word intervals and a
  stable phone vocabulary for its toy audio.
- `extract_features.py --alignments ... --phone-vocab ...` projects those
  intervals to codec frames. It canonicalizes word timing and applies the same
  time warp to `Q1`, the `Q1:8` target, MPM, and optional SSL features.
- The canonical schedule preserves utterance length, equalizes word durations,
  and maps measurable (at least 10 ms) inter-word pauses to 50 ms (clamped for
  short phrases). No pause is invented when word intervals are contiguous.
  Original word duration/pause values are retained in a three-channel rhythm
  feature.
- MPM features are centered inside each canonical word to emphasize local
  contour. Phone IDs, word position, and word-boundary pulses remain aligned
  on the canonical timeline.
- `DiffAnon` now has optional rhythm, phone/word-structure, and SSL projections.
  Dimensions are inferred from feature caches; old feature caches and
  checkpoints keep the old model path.
- DDIM accepts independent within-word and rhythm guidance. Structure and SSL
  remain active in the base prediction; within/rhythm conditions can each be
  ablated. The `anonymize_wav.py` path accepts the source alignment and applies
  the same canonical timing warp before sampling.
- SSL extraction uses a locally installed Transformers model only. The cache
  and checkpoint record its resolved local directory, and inference checks it.

## Alignment schema

One JSON object per line:

```json
{"path":"train/utt001.wav","phones":[{"label":"HH","start":0.00,"end":0.08,"word_id":0},{"label":"AH0","start":0.08,"end":0.24,"word_id":0}],"words":[{"text":"hello","start":0.00,"end":0.24}]}
```

Times are seconds, intervals are half-open, and `phone.word_id` is zero-based
into the `words` array. `phone_vocab.json` maps phone labels to unique positive
IDs; ID 0 is reserved for silence/padding. The implementation deliberately
requires external forced alignment for real speech; it does not ship an
aligner or infer boundaries from arbitrary audio.

The cache and checkpoint store a stable digest of the phone-to-ID mapping;
waveform inference rejects a different vocabulary. SSL caches/checkpoints
similarly record the local model directory identifier.

## Example

```powershell
python extract_features.py --manifest train.tsv --codec checkpoints\codec.pt `
  --mpm checkpoints\mpm.pt --speaker checkpoints\speaker.pt `
  --alignments train_alignments.jsonl --phone-vocab phone_vocab.json `
  --output features_hierarchical --device cuda

python train.py --features features_hierarchical --steps 400000 `
  --out checkpoints\diffanon_hierarchical.pt --device cuda

python infer.py --checkpoint checkpoints\diffanon_hierarchical.pt `
  --input features_hierarchical\utt001.npz --output work\anon.npy `
  --within-guidance 1 --rhythm-guidance 0 --steps 100
```

`within=1, rhythm=0` uses the canonicalized timing and local MPM contour while
omitting the original cross-word duration/pause condition. `rhythm=1` adds
that source rhythm condition back. The codec output still has the same total
duration as the input; this is not a learned variable-duration synthesizer.

## Verification performed

- `python -m compileall -q .` and `python smoke_test.py` pass. The smoke test
  covers legacy sampling, hierarchical training loss, separate CFG calls,
  interval projection, canonical timing, and frame warping.
- A fresh 2-speaker toy corpus (6 train / 2 validation utterances) was generated
  for the checked run; the curated outputs are under `examples/hierarchy`.
  Feature extraction with phone/word alignment,
  a 4-step CPU training run, cache inference, and `anonymize_wav.py` all
  completed. The tiny run produced `[1,68,64]` codec outputs and a 1.36-second
  WAV. Same-noise within-only vs rhythm-only outputs differed by RMS 0.0181.
- The final cache/checkpoint vocabulary-digest path was also exercised with a
  2-step CPU fit, feature-cache inference, and waveform inference; the same
  `[1,68,64]` output shape and 1.36-second waveform were produced.
- The pre-existing checkpoint path was separately checked with an old feature
  cache; legacy inference still produced `[1,52,64]` output.

These are interface/shape checks, not useful quality or privacy metrics: four
optimizer steps are far below a meaningful training run, and the toy corpus is
harmonic/formant synthesis rather than natural speech. No local HuBERT or
wav2vec2 weights were available in this run, so the SSL branch is implemented
but not empirically exercised. Forced-alignment quality, codec interpolation
artifacts, ASR intelligibility, speaker privacy, and natural-speech rhythm
control still need evaluation on a properly licensed corpus and official
protocols.

The raw SSL projection is not guaranteed to be speaker-invariant; using
HuBERT/wav2vec2 features does not itself remove speaker information. Layer
selection or a speaker-adversarial/content-disentanglement objective should be
evaluated separately.
