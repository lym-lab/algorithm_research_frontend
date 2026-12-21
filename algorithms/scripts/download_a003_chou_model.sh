#!/usr/bin/env bash
# 下载 A003 (Chou's AdaIN-VC) 官方预训练权重到 repos/a003/acsac/chou_model/
#
# 来源：官方实现 jjery2243542/adaptive_voice_conversion 的 README（NTU 服务器直链，不需要 Google Drive）
#   http://speech.ee.ntu.edu.tw/~jjery2243542/resource/model/is19/vctk_model.ckpt   (约 34 MB)
#   http://speech.ee.ntu.edu.tw/~jjery2243542/resource/model/is19/attr.pkl          (约 4 KB)
#
# 说明：作者原仓库 projectcejorp/project 的 Google Drive 数据链接已失效；
#       我们改用官方实现的同一预训练权重（论文 5.1 节写明用的就是 Attack-VC 官方实现里的模型），
#       并用 attr.pkl 里的 512 维 mean/std。权重不随仓库提交，需运行本脚本下载。
set -eu

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"                 # algorithms/
DEST="$ROOT/repos/a003/acsac/chou_model"
CONFIG="$ROOT/patches/a003_chou_model_config.yaml"

mkdir -p "$DEST"

echo "下载 model.ckpt (34 MB) ..."
if [ -x "$HERE/parallel_get.sh" ]; then
  # 单连接在 NTU 服务器上很慢，优先用并行分段
  bash "$HERE/parallel_get.sh" \
    "http://speech.ee.ntu.edu.tw/~jjery2243542/resource/model/is19/vctk_model.ckpt" \
    "$DEST/model.ckpt" 16
else
  curl -sL --retry 3 -o "$DEST/model.ckpt" \
    "http://speech.ee.ntu.edu.tw/~jjery2243542/resource/model/is19/vctk_model.ckpt"
fi

echo "下载 attr.pkl ..."
curl -sL --retry 3 -o "$DEST/attr.pkl" \
  "http://speech.ee.ntu.edu.tw/~jjery2243542/resource/model/is19/attr.pkl"

echo "写入 config.yaml（A003 的 AdaInVC 需要 model: 这层包装）"
cp "$CONFIG" "$DEST/config.yaml"

ls -la "$DEST"
echo "完成。"
