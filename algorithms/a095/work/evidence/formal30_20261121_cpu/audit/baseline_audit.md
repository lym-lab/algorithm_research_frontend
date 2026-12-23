# Seed-VC Built-in Anonymization Baseline Audit

- Created: 2026-11-21T12:54:03+00:00
- Manifest: `/root/research/A095-reproduction/work/experiments/data_formal/manifest.json`
- Samples: ['ls_m174', 'ls_f84']; steps: 5; seed: 1234

## Invariants

| Check | Result | Detail |
| --- | --- | --- |
| ls_f84: ignored inputs leave raw waveform unchanged | PASS | identical to base: ['9cf7be584eb3f59cb1c52ff195cba7f9cf30980bfec5652a109f04d5531f7813', '9cf7be584eb3f59cb1c52ff195cba7f9cf30980bfec5652a109f04d5531f7813', '9cf7be584eb3f59cb1c52ff195cba7f9cf30980bfec5652a109f04d5531f7813', '9cf7be584eb3f59cb1c52ff195cba7f9cf30980bfec5652a109f04d5531f7813']; expected ['ar_target_a', 'ar_target_b', 'cfg2_high', 'projection_token'] |
| ls_f84: AR receives an empty external target | PASS | all recorded AR calls have target_tokens=0 |
| ls_f84: external AR target does not change CFM prompt length | PASS | prompt_frames=[604] |
| ls_f84: source-condition override changes output | PASS | stage2_zero_condition=False must differ from base |
| ls_f84: CFM target identity changes output | PASS | target=pool must differ from target=source |
| ls_m174: ignored inputs leave raw waveform unchanged | PASS | identical to base: ['fa4a3f7331b82f38e233a4e6ca1f1d3b4be8ac1d9d73f358f47431c2c3d0c0a9', 'fa4a3f7331b82f38e233a4e6ca1f1d3b4be8ac1d9d73f358f47431c2c3d0c0a9', 'fa4a3f7331b82f38e233a4e6ca1f1d3b4be8ac1d9d73f358f47431c2c3d0c0a9', 'fa4a3f7331b82f38e233a4e6ca1f1d3b4be8ac1d9d73f358f47431c2c3d0c0a9']; expected ['ar_target_a', 'ar_target_b', 'cfg2_high', 'projection_token'] |
| ls_m174: AR receives an empty external target | PASS | all recorded AR calls have target_tokens=0 |
| ls_m174: external AR target does not change CFM prompt length | PASS | prompt_frames=[605] |
| ls_m174: source-condition override changes output | PASS | stage2_zero_condition=False must differ from base |
| ls_m174: CFM target identity changes output | PASS | target=pool must differ from target=source |
| ls_m174: cfg1 changes output | PASS | cfg1=0.2 and 1.2 must both differ from 0.7 |
| ls_m174: non-convert_style bypasses AR | PASS | ar_generate_calls=0 |

## Runs

| Sample | Case | Target | AR target | cfg | proj | AR calls | target tokens | CFM zero | prompt frames | raw peak | raw sha256 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ls_f84 | ar_target_a | `ls_f84.wav` | `tgt_f6313.wav` | (0.7,0.7) | smooth | 1 | [0] | True | [604] | 1.08779 | `9cf7be584eb3f59c` |
| ls_f84 | ar_target_b | `ls_f84.wav` | `tgt_f6319.wav` | (0.7,0.7) | smooth | 1 | [0] | True | [604] | 1.08779 | `9cf7be584eb3f59c` |
| ls_f84 | base | `ls_f84.wav` | `none` | (0.7,0.7) | smooth | 1 | [0] | True | [604] | 1.08779 | `9cf7be584eb3f59c` |
| ls_f84 | cfg2_high | `ls_f84.wav` | `none` | (0.7,2.8) | smooth | 1 | [0] | True | [604] | 1.08779 | `9cf7be584eb3f59c` |
| ls_f84 | projection_token | `ls_f84.wav` | `none` | (0.7,0.7) | token | 1 | [0] | True | [604] | 1.08779 | `9cf7be584eb3f59c` |
| ls_f84 | stage2_source_condition | `ls_f84.wav` | `none` | (0.7,0.7) | smooth | 1 | [0] | False | [604] | 1.079792 | `dffc0e197d6c1d2d` |
| ls_f84 | target_pool_a | `tgt_f6313.wav` | `none` | (0.7,0.7) | smooth | 1 | [0] | True | [387] | 1.113391 | `f3d8869206053c19` |
| ls_m174 | ar_target_a | `ls_m174.wav` | `tgt_m5694.wav` | (0.7,0.7) | smooth | 1 | [0] | True | [605] | 1.12063 | `fa4a3f7331b82f38` |
| ls_m174 | ar_target_b | `ls_m174.wav` | `tgt_m6241.wav` | (0.7,0.7) | smooth | 1 | [0] | True | [605] | 1.12063 | `fa4a3f7331b82f38` |
| ls_m174 | base | `ls_m174.wav` | `none` | (0.7,0.7) | smooth | 1 | [0] | True | [605] | 1.12063 | `fa4a3f7331b82f38` |
| ls_m174 | cfg1_high | `ls_m174.wav` | `none` | (1.2,0.7) | smooth | 1 | [0] | True | [605] | 1.233009 | `42edc92d25423e78` |
| ls_m174 | cfg1_low | `ls_m174.wav` | `none` | (0.2,0.7) | smooth | 1 | [0] | True | [605] | 0.539498 | `07566f7981b1330a` |
| ls_m174 | cfg2_high | `ls_m174.wav` | `none` | (0.7,2.8) | smooth | 1 | [0] | True | [605] | 1.12063 | `fa4a3f7331b82f38` |
| ls_m174 | no_convert_style | `ls_m174.wav` | `none` | (0.7,0.7) | smooth | 0 | [] | True | [605] | 1.051396 | `282c4b39b0d8c93b` |
| ls_m174 | projection_token | `ls_m174.wav` | `none` | (0.7,0.7) | token | 1 | [0] | True | [605] | 1.12063 | `fa4a3f7331b82f38` |
| ls_m174 | stage2_source_condition | `ls_m174.wav` | `none` | (0.7,0.7) | smooth | 1 | [0] | False | [605] | 1.028768 | `50915d2058df2e4d` |
| ls_m174 | target_pool_a | `tgt_m5694.wav` | `none` | (0.7,0.7) | smooth | 1 | [0] | True | [393] | 1.009209 | `6de366cd916a771f` |

## Core file hashes

- `inference_v2.py`: `d11a317eaa3c4f6340f9c229fe067c0f32fc55e880f52b9793640195e5caa95e`
- `modules/v2/vc_wrapper.py`: `3e8e66510a21c186347aefc559abcfc713fd7eba74d8942935cd9d75beec7c07`
- `modules/v2/cfm.py`: `f7c61f10f6363b5335d2ef6ce5c48d84e4c30b5b058145544c8675484a43265e`
- `modules/bigvgan/bigvgan.py`: `426f78b61574337a20bb4d12d093acac8691885471e43aecb561906d001c6264`