# Long-form and dialogue-aware anonymization

This extension adds an offline conversation orchestrator around the utterance
DiffAnon model and an optional neural dialogue-context condition. It is aimed
at suppressing identity cues that occur across utterances: habitual response
latency, speaker-specific turn length/content rate, and repeated pause timing.
It preserves turn order, the linguistic/semantic conditions inside every turn,
and one stable pseudo-speaker assignment per source speaker for the complete
conversation.

It is an experimental implementation, not evidence that a recording is
anonymous. Real privacy and utility must be evaluated with held-out ASV, ASR,
and listening tests.

## What is controlled

`DialogueTimingController` constructs a new, speaker-independent timeline:

- turn durations move toward a conversation-wide seconds-per-content-unit
  target, with bounded pitch-preserving time stretch;
- speaker-change response gaps and same-speaker continuation gaps move toward
  separate conversation-wide robust medians (or explicit CLI targets);
- order, text, phone/word structure, and source-speaker labels are unchanged;
- source-speaker labels select stable pseudo-speaker vectors, but are never
  included in the neural dialogue context.

The optional 8-D frame-repeated context contains normalized turn position,
speaker-change state, anonymized target gap/duration, content-unit count,
previous anonymized duration, next-speaker-change state, and same-speaker run
length. A SHA-256 contract ID is stored in context JSONL, feature caches, and
checkpoints. Training and inference reject missing or incompatible context.

Long turns are split at aligned word boundaries when possible, otherwise at a
local low-energy point. Chunks never exceed `--max-turn-seconds` apart from
sample rounding. They are cross-faded after generation, then the completed
turn is pitch-preservingly stretched onto the anonymized conversation timeline.

## Turn annotation

Use a JSON object with a `turns` list, a JSON list, or JSONL. `start` and `end`
are seconds in the original conversation. Phone/word intervals may be either
conversation-absolute or turn-relative; they are localized automatically.

```json
{
  "turns": [
    {
      "id": "turn0000",
      "start": 0.20,
      "end": 1.35,
      "speaker": "speaker_a",
      "text": "hello there",
      "phones": [
        {"label": "HH", "start": 0.00, "end": 0.08, "word_id": 0}
      ],
      "words": [
        {"text": "hello", "start": 0.00, "end": 0.42}
      ]
    }
  ]
}
```

Mono overlaps are rejected: a mixed waveform cannot safely assign acoustic
content to both speakers. Provide separated stems or run diarization/source
separation first. `--auto-vad` is a dependency-light single-speaker segmenter,
not speaker diarization, and therefore assigns every detected region to
`speaker0`.

## Prepare context-conditioned training data

```powershell
python prepare_dialogue_segments.py `
  --source data\conversation.wav --turns data\conversation.json `
  --output work\dialogue_segments --normalize-turn-duration

python extract_features.py `
  --manifest work\dialogue_segments\manifest.tsv `
  --alignments work\dialogue_segments\alignments.jsonl `
  --phone-vocab phone_vocab.json `
  --dialogue-contexts work\dialogue_segments\dialogue_contexts.jsonl `
  --codec checkpoints\codec.pt --mpm checkpoints\mpm.pt `
  --speaker checkpoints\speaker.pt --output features_dialogue --device cuda

python train.py --features features_dialogue --out checkpoints\dialogue.pt `
  --steps 400000 --batch-size 8 --device cuda
```

`prepare_dialogue_segments.py` writes:

- `turns/*.wav` and `manifest.tsv`;
- `dialogue_contexts.jsonl` with the 8-D context and contract ID;
- `alignments.jsonl` when every turn is aligned;
- `timing_plan.json` with source/target timelines and per-speaker dispersion.

When `--normalize-turn-duration` is enabled, audio, phone intervals, word
intervals, and optional rhythm-duration fields are all scaled together.

## Anonymize a complete conversation

```powershell
python anonymize_dialogue.py `
  --source data\conversation.wav --turns data\conversation.json `
  --pseudo-pool work\pseudo_speakers.npz `
  --codec checkpoints\codec.pt --mpm checkpoints\mpm.pt `
  --speaker checkpoints\speaker.pt --diffusion checkpoints\dialogue.pt `
  --phone-vocab phone_vocab.json --max-turn-seconds 15 `
  --within-guidance 1.0 --rhythm-guidance 0.0 --steps 100 `
  --output work\anonymous_conversation.wav --device cuda
```

The output JSON report records the source-to-pseudo identity mapping, chunk
count per turn, source/target timing profiles, controller settings, and whether
the checkpoint used neural dialogue context. The same source speaker always
uses the same mapping in a run. Use a pseudo pool disjoint from the protected
speakers. If a pool has fewer entries than the conversation has speakers,
entries are reused and multiple conversational roles may share a voice; the
mapping in the report makes this explicit.

A legacy utterance checkpoint (`dialogue_context_dim=0`) can still use the
outer timeline controller, stable pseudo-speaker mapping, chunking, and final
assembly. It simply does not receive the 8-D condition. A checkpoint trained
with dialogue context requires it and rejects ordinary context-free caches.

## Local mechanism check

The bundled synthetic check created 8 turns from 4 toy speakers and forced a
0.7-second chunk limit. It produced 17 chunks, retained one mapping per source
speaker, and assembled a 12.145-second mono WAV. The timing planner changed:

| Diagnostic | Source | Controlled target |
|---|---:|---:|
| Between-speaker median turn-duration dispersion | 0.16056 | 0.04909 |
| Between-speaker median response-gap dispersion | 0.64470 | 0.00000 |

These values only show that the requested mechanism acts on deliberately
speaker-specific synthetic timing. They do not measure natural-speech quality,
speaker verification EER, or re-identification resistance.

## Current limits

- Processing is offline and holds the conversation waveform in memory; it is
  chunked for generation but is not a low-latency streaming system.
- Turn annotations/diarization and, for hierarchical checkpoints, forced
  phone/word alignment are external prerequisites.
- Acoustic overlap in mono audio is unsupported.
- Pitch-preserving time stretch is approximate and can artifact at aggressive
  ratios; defaults clamp each turn to 0.80--1.25x.
- Stable pseudonyms are deterministic only for the same speaker set, pool,
  seed, and sorted speaker labels. Persist the reported mapping if identities
  must remain stable across separate conversations.
- The 8-D context is deliberately small and de-identified. It does not model
  discourse semantics beyond the existing semantic/linguistic conditions.
- Real claims require evaluation on conversational speech with cross-session
  ASV attacks, ASR/semantic utility, emotion/prosody utility, and human tests.
