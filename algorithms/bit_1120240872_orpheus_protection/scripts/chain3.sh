#!/bin/bash
# 加分项改进实验:编码近似EOT → 全链验证 → 信道评测(对比r12final的恢复量)
cd /home/study/orpheus
./venv/bin/python scripts/run_protected_eval.py \
  --clip /home/study/orpheus/experiments/baseline/clips/Al_James_-_Schoolboy_Facination.stem.mp4_000_mix.wav \
  --ref /home/study/orpheus/experiments/baseline/clips/farref_voc.wav \
  --T 500 --enc ens3 --lr 0.03 --lam-SEP 10 --lam-VS 2 --lam-CONT 5 --eot --id-on-vocals \
  --tag r13_codeceot
./venv/bin/python scripts/run_channel_eval.py --tag r13_codeceot
./venv/bin/python scripts/channel_mechanism.py --tag r13_codeceot
echo CHAIN3_ALL_DONE
