# MaskMark · group_a073_maskmark

Independent reproduction of O'Reilly et al., ICASSP 2024. Run from this directory with Python 3.10, PyTorch 2.6 and the dependencies in `requirements.txt`. Put FFmpeg with libmp3lame and libvorbis on PATH for codec tests and M4A decoding. WB-PESQ is optional. STOI is not computed.

For the submitted model, use the [download link and hash in the root README](../../README.md). Put `maskmark_a073_step20k.pt` in the repository's `models/` directory. From the repository root, `python scripts/launch_maskmark.py --no-browser` serves the course API and the three-step audio demo on loopback. The commands below run from this algorithm directory.

## Local checks

```powershell
conda activate maskmark
python -m pytest -q
python scripts/smoke_test.py --steps 200
python scripts/eval.py --synthetic-demo --num-samples 8 --output-dir runs/demo
python scripts/generate_samples.py --synthetic-demo --output-dir runs/sample
```

Without weights these commands exercise the pipeline only. Check `checkpoint_loaded` before interpreting scores. No weights or training data are included.

## Huawei Cloud GPU ECS and ModelArts

On Linux, activate your ModelArts/Conda environment first. With no project `.venv`, setup reuses an active Python 3 with CUDA PyTorch ≥ 2.0. Use `USE_EXISTING_PYTHON=1 bash scripts/setup_huawei_t4.sh` to prefer it even when a venv exists. Otherwise setup uses or creates `.venv` on GPU ECS (default wheel needs a CUDA 12.4 compatible driver). T4, V100, L4 and other CUDA devices are accepted. Set `PIP_INDEX_URL` to override the Tsinghua mirror for Python dependencies. Setup checks FFmpeg and saves the interpreter path in `runs/training-python` for the launcher. Rerun setup after moving environments.

The downloader resumes VCTK 0.92 under `/data`, accepts `VCTK_URL` and `DATA_ROOT` overrides, and prints the training command after counting speakers and FLACs. Use a writable persistent path on ModelArts. A previously extracted corpus is checked in place. Set `noise_root` and `rir_root` in `configs/huawei_t4.yaml` to use real noise and room responses. Empty settings use generated substitutes.

```bash
bash scripts/setup_huawei_t4.sh
DATA_ROOT=/data bash scripts/download_vctk.sh
bash scripts/run_train_t4.sh --data-root /data/VCTK-Corpus-0.92/wav48_silence_trimmed
tail -f runs/t4/train.log
# After interruption
bash scripts/run_train_t4.sh --resume --data-root /data/VCTK-Corpus-0.92/wav48_silence_trimmed
```

The checked-in training preset is named after the original T4 plan. The actual 70,000-step run used a P100 with generated noise and room responses. It combined BCE with an MR-STFT loss weighted at 0.01 for steps 1–2,000, rising linearly to 0.035 at step 10,000. The optional gradient balancer was not used in that run. FP16 AMP uses 16 clips × 4 accumulation steps. The launcher accepts `OUTPUT`, `RESUME_FROM` and extra training flags such as `--data-root /data/speech`. Use the same data settings on resume. Atomic `last.pt` contains optimizer, RNG, keys and metrics. `best.pt` maximizes validation TPR at the target FPR, preferring lower validation loss on ties. Set `--milestone-every 0` to disable snapshots every 10,000 steps.

## Evaluation and samples

```bash
python_bin=$(cat runs/training-python)  # Or set python_bin=python in your active environment
"$python_bin" scripts/eval.py --checkpoint ../../models/maskmark_a073_step20k.pt --real-dir /data/heldout --synth-dir /data/tts --num-samples 200 --seed 73 --device cpu --output-dir runs/eval
"$python_bin" scripts/generate_samples.py --checkpoint ../../models/maskmark_a073_step20k.pt --input example.wav --output-dir runs/recreated_sample
```

Use held-out speakers. Each supplied directory is evaluated separately, with subdirectories real and synthetic when both are supplied. The default is 200 pairs per source. Each pair uses one random key and a two-second excerpt, padding short clips. Files repeat after exhausting the directory. All transforms run by default. Select a subset with `--transforms clean noise lowpass`. Clean is always included.

Each channel calibrates its own threshold on that channel's negatives using the training tie rule. Reported FPR is in-sample and may be below 1%, especially for fewer than 100 pairs. BER uses the best window. SNR and optional WB-PESQ measure embedding quality before attacks. Missing or invalid PESQ yields null. Outputs are eval_report.json, eval_summary.csv, roc_clean.png and robustness_bars.png.

`MaskMarkInference(checkpoint, device)` accepts mono or stereo float audio. `embed(..., restore_rate=True)` returns waveform at the source rate and wm_wav at 48 kHz. `detect(..., key_id=None)` searches all keys. Pool search and long clips can increase false positives relative to single-key two-second calibration. Threshold priority is explicit override, checkpoint, validation history, config, then 0.62.

## Huawei Cloud CPU ECS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
export MASKMARK_CHECKPOINT="$PWD/../../models/maskmark_a073_step20k.pt"
test -s "$MASKMARK_CHECKPOINT" || exit 1
export MASKMARK_DEVICE=cpu MASKMARK_WORK_DIR=/srv/maskmark/jobs MASKMARK_TTL_SECONDS=3600
python -m uvicorn server.app:app --host 127.0.0.1 --port 8000
```

Use a dedicated writable jobs directory. Defaults are CPU, runs/jobs and 3600 seconds. Expired files are removed on subsequent requests. CUDA is supported with a CUDA wheel. This API-only mode lacks the studio routes. For a complete local or SSH-tunnel demo, use the root launcher and [deployment guide](../../docs/华为云运行说明.md). Keep the unauthenticated server on loopback.

```bash
curl http://localhost:8000/health
curl -F audio=@example.wav -F method_id=group_a073_maskmark \
  -F 'parameters={"mode":"embed_and_verify","key_id":0,"threshold":0.73,"attack_type":"lowpass"}' \
  http://localhost:8000/process
```

Uploads must be nonempty and at most 25 MiB. Use WAV, FLAC, MP3, OGG or M4A. Modes are embed_and_verify, embed and detect. Key IDs range from 0 to 63. Omit threshold to use calibration or pass 0.5–1.0. The default attack is none. Output WAV contains the processed preview after any attack. Analysis and report omit unavailable measurements. Resolve /files URLs against the API origin. Errors return a non-2xx status and an error string. The API allows all origins and has no authentication. Limit public traffic and decoded resource usage at deployment.
