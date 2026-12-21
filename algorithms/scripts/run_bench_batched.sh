#!/usr/bin/env bash
# A040 七方法横向对比 —— 分批可续跑版
#
# 原 benchmark.py 要把 7 个方法全部跑完才写 scores.csv，中途停就全丢。
# 这里改成一次只跑一个方法、跑完立刻落盘，已完成的自动跳过。
# 中断后重跑同一条命令即可续上。
#
# 用法：
#   bash run_bench_batched.sh            # 跑所有还没跑的方法
#   bash run_bench_batched.sh WavMark    # 只跑指定方法
#   bash run_bench_batched.sh --merge    # 只把已有结果合并成总表

set -u
ROOT="D:/大三上/语音识别与合成"
PY="/d/ANACONDA3/envs/latentmark/python.exe"
SRC="$ROOT/repos/Latent-Mark/watermark_research/src"
BENCH="$ROOT/data/bench"
OUT="$ROOT/results/a040_full"

# huggingface.co 本机不通，三个 baseline 的权重下载都走 huggingface_hub，必须指镜像
export HF_ENDPOINT=https://hf-mirror.com

# 方法名 -> 额外参数（Joint 需要指定联合优化的编解码器视图）
declare -A EXTRA=(
  ["Latent-Cluster"]=""
  ["Latent-PCA"]=""
  ["Latent-Random"]=""
  ["Latent-Joint"]="--joint_views snac_32 dac_16 dac_44"
  ["AudioSeal"]=""
  ["WavMark"]=""
  ["SilentCipher"]="--silentcipher_ckpt $ROOT/ckpts/silentcipher_44k"
)
ORDER=(Latent-Cluster Latent-PCA Latent-Random AudioSeal WavMark SilentCipher Latent-Joint)

# 每次都从源数据重建评测目录（只是复制，约 8 MB，几秒）
mkdir -p "$BENCH/LibriSpeech" "$OUT"
cp -f "$ROOT"/data/calib/*.flac "$ROOT"/data/test/*.flac "$BENCH/LibriSpeech/" 2>/dev/null

if [ "${1:-}" = "--merge" ]; then
  MERGE_ONLY=1
else
  MERGE_ONLY=0
  [ $# -gt 0 ] && ORDER=("$@")
fi

if [ "$MERGE_ONLY" = "0" ]; then
  for M in "${ORDER[@]}"; do
    DONE="$OUT/$M/LibriSpeech/summary.csv"
    if [ -f "$DONE" ]; then
      echo "[跳过] $M 已有结果"
      continue
    fi
    echo ""
    echo "=========== $M ==========="
    START=$(date +%s)
    LOG="$ROOT/logs/bench_$M.log"
    # shellcheck disable=SC2086
    (cd "$SRC" && "$PY" -u benchmark.py \
        --base_dir "$BENCH" --datasets LibriSpeech \
        --methods "$M" ${EXTRA[$M]} \
        --attacks snac_24 gaussian amplitude lowpass resample \
        --filecount 10 --calib_files 30 --seconds 5 \
        --out "$OUT/$M" > "$LOG" 2>&1)
    END=$(date +%s)
    if [ -f "$DONE" ]; then
      echo "[完成] $M  用时 $(( (END-START)/60 )) 分 $(( (END-START)%60 )) 秒"
    else
      echo "[失败] $M 未产出 summary.csv，可重跑本命令续上"
    fi
  done
fi

echo ""
echo "=========== 合并总表 ==========="
"$PY" - <<'PYEOF'
import glob, os
import pandas as pd
OUT = r"D:/大三上/语音识别与合成/results/a040_full"
frames = []
for p in sorted(glob.glob(os.path.join(OUT, "*", "LibriSpeech", "summary.csv"))):
    method = os.path.basename(os.path.dirname(os.path.dirname(p)))
    d = pd.read_csv(p)
    d.insert(0, "method_dir", method)
    frames.append(d)
if not frames:
    print("还没有任何已完成的结果")
else:
    all_df = pd.concat(frames, ignore_index=True)
    all_df.to_csv(os.path.join(OUT, "summary_all.csv"), index=False)
    done = sorted(all_df["method_dir"].unique())
    print(f"已合并 {len(done)} 个方法: {', '.join(done)}")
    print(all_df.to_string(index=False))
PYEOF
