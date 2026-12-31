# Role B implementation decisions

## Evidence boundary

The full 47-page PDF supplied on 2026-12-18 is now the primary evidence.
`PAPER_AUDIT.md` records verified table locations, missing baseline definitions
and conflicts. The earlier public-page access limitation is no longer a
full-text blocker. Current code remains a development interpretation, not an
exact reconstruction of the undisclosed comparison architectures.

## Baseline watermark interpretations

- `qim-v3-pcm16` quantizes one fixed FFT magnitude bin per non-overlapping
  frame and repeats each bit. The blind step is computed from the RMS of other
  received spectral bins, with an explicit floor to survive PCM16 rounding.
  The floor breaks pure gain invariance; gain-attack errors remain reported.
- `ssaw-v1` adds a deterministic, zero-mean pseudo-random sequence scaled by
  frame RMS. It is blind given the public seed and frame origin.
- `phase-v1` encodes the sign of a fixed FFT-bin phase difference and repeats
  each bit. It is blind given the public bin indices and frame origin.

These methods are genuine signal-processing embed/extract loops, not simulated
scores. They are controlled interpretations because the paper does not publish
the baseline formulas or parameters.

## Model interpretations

CNN and DCNN follow local two-stage convolutional definitions with adaptive
pooling. DCNN activation controls for paper Table 11 use the same DCNN
architecture with ReLU/Swish/sigmoid/tanh at the same 10-epoch budget; the local
sigmoid run fails to leave chance and is retained as a negative result. DNN is
a three-layer perceptron. The v2 DNN adds train-only global input
standardization and a batch-normalization layer after its first affine layer;
the v1 DNN (raw inputs, dropout) is retained. DBN uses layerwise CD-k RBM
pretraining (Gaussian visibles first, Bernoulli later), followed by discriminative
fine-tuning. The v2 DBN uses two sigmoid belief layers, train-only global input
standardization and hidden batch normalization; the v1 three-layer DBN is retained.
None of these exact comparison architectures is specified by the paper.

The B-side STFT adapter produces `1x128x128` blocks for independent development.
It must not be presented as the paper's PC-DWT/CSVD block. Once A freezes the
main-method block adapter, optimizer and architecture comparisons on the main
method must be retrained from scratch with that adapter.

## Attack and alignment rules

All strengths live in `configs/attacks.yaml`. Non-desynchronizing attacks use
the declared frame origin. Time-scale, crop-with-removal, and jitter results
must use a deterministic synchronization procedure fixed on validation data;
manual or label-guided realignment of the test set is prohibited.
The current grid is evaluated at the declared origin, without a synchronization
correction. Crop currently means middle erasure, not deletion. All attack
strengths are implementation choices. The v2 attack protocol quantizes before and
after the attack with A's floor-based PCM16 convention (`floor(x*32768)/32768`),
which matches A's `core.pcm` and avoids an extra one-LSB mismatch against the
clean rows. Whole-clip and embedded-region quality are distinguished. No receiver
synchronization is applied; desynchronizing attacks are therefore reported as
fixed-origin results, not as recovery success.

## Security comparison rules

ECC and RSA are hybrid encryption controls using AES-GCM for the payload. DH is
explicitly X25519 key agreement followed by AES-GCM, not a standalone image
cipher. ElGamal uses a documented finite-field group. Key sizes, serialization,
ciphertext expansion, round-trip success, and timing must be reported. These
controls are not substitutes for the paper's incompletely specified BCC.

