#!/usr/bin/env bash
# 一键下载论文复现所需的数据集（只含公开可得的；授权数据见 docs/datasets.md）
# 用法：
#   bash deploy/fetch_datasets.sh            # 默认下 LibriTTS test-clean + LibriSpeech test-clean
#   WHAT=all bash deploy/fetch_datasets.sh   # 加下 THCHS30 / train-clean-100 等大件
#   MIRROR=https://www.openslr.org/resources bash deploy/fetch_datasets.sh
set -uo pipefail
cd "$(dirname "$0")/.."
DEST="${DEST:-data/src}"
WHAT="${WHAT:-core}"
# 实测：magicdatatech 镜像在国内快很多（3.4 MB/s vs OpenSLR 直连 35 KB/s）
MIRROR="${MIRROR:-https://openslr.magicdatatech.com/resources}"
mkdir -p "$DEST"

fetch() {  # url dest
  local url="$1" dest="$2"
  if [ -s "$dest" ]; then echo "  已存在，跳过 $(basename "$dest")"; return 0; fi
  echo "  下载 $url"
  curl -fL --retry 5 --retry-delay 3 -C - -o "$dest.part" "$url" || { echo "  失败 $url"; return 1; }
  mv "$dest.part" "$dest"
  echo "  -> $(du -h "$dest" | cut -f1)"
}

echo "==> a009 / 通用：LibriSpeech test-clean（346 MB，论文的 5 个 ASV 都在这个集上评）"
fetch "$MIRROR/12/test-clean.tar.gz" "$DEST/librispeech_test_clean.tar.gz"

echo "==> a001 主数据集：LibriTTS test-clean（1.2 GB，24 kHz）"
fetch "$MIRROR/60/test-clean.tar.gz" "$DEST/libritts_test_clean.tar.gz"

if [ "$WHAT" = "all" ]; then
  echo "==> a001 中文：THCHS30（6.4 GB）"
  fetch "$MIRROR/18/data_thchs30.tgz" "$DEST/data_thchs30.tgz"
  echo "==> LibriSpeech train-clean-100（6.4 GB，VPC / 半知情 ASV 训练用）"
  fetch "$MIRROR/12/train-clean-100.tar.gz" "$DEST/librispeech_train_clean_100.tar.gz"
  echo "==> LibriTTS train-clean-100（7.7 GB，微调 TTS 用，课程不做训练可跳过）"
  fetch "$MIRROR/60/train-clean-100.tar.gz" "$DEST/libritts_train_clean_100.tar.gz"
fi

echo "==> 解压"
cd "$DEST"
for f in *.tar.gz *.tgz; do
  [ -e "$f" ] || continue
  case "$f" in
    librispeech_test_clean.tar.gz) echo "  $f -> LibriSpeech/"; tar xzf "$f" ;;
    libritts_test_clean.tar.gz)    echo "  $f -> LibriTTS/";     tar xzf "$f" ;;
    librispeech_train_clean_100.tar.gz) echo "  $f -> LibriSpeech/"; tar xzf "$f" ;;
    libritts_train_clean_100.tar.gz)    echo "  $f -> LibriTTS/";     tar xzf "$f" ;;
    data_thchs30.tgz) echo "  $f -> data_thchs30/"; tar xzf "$f" ;;
    *) : ;;
  esac
done

echo "==> 完成，目录：$(pwd)"
du -sh ./* 2>/dev/null | sort -h | tail -6
