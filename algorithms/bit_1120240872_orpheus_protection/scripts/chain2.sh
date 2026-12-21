#!/bin/bash
# 流水线:信道评测(加分项) → AntiFake 保护混音 → 过攻击链出基线第二行
cd /home/study/orpheus
./venv/bin/python scripts/run_channel_eval.py --tag r12final
ffmpeg -y -loglevel error -i experiments/baseline/clips/Al_James_-_Schoolboy_Facination.stem.mp4_000_mix.wav -acodec pcm_s16le -ac 1 -ar 16000 /tmp/af_mix_input.wav
cd repos/AntiFake
SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy ~/miniconda3/envs/antifake/bin/python run_ours.py /tmp/af_mix_input.wav /tmp/af_mix_protected.wav
cd /home/study/orpheus
./venv/bin/python scripts/run_baseline.py --clip /tmp/af_mix_protected.wav --ref /home/study/orpheus/experiments/baseline/clips/farref_voc.wav --tag antifake_mix
echo CHAIN2_ALL_DONE
