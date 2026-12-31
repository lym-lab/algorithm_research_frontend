# 权重清单、下载来源与放置位置

仓库不提交模型权重（提交指南与自查清单都要求不夹带权重、环境包）。这里给出每份权重的来源、大小、放置位置和校验值；各方法目录下的 `WEIGHTS.md` 有对应的空目录骨架说明：

- [algorithms/group_lcxzhy_f0_anonymization/WEIGHTS.md](../algorithms/group_lcxzhy_f0_anonymization/WEIGHTS.md)
- [algorithms/t8_speaker_anonymization/WEIGHTS.md](../algorithms/t8_speaker_anonymization/WEIGHTS.md)

## 网盘权重包（269 个权重文件，4.90 GB）

网盘 `音频算法权重/` 已按仓库根目录的层级放好，解压后把 `algorithms/` 整个拖进提交包根目录合并即可；`README.md`、`SHA256SUMS.txt`、`place_weights.py` 留在外面，不用复制。

- [weights_manifest.csv](weights_manifest.csv)：逐文件对照表，列依次是 `文件名`、`放回位置（仓库根下）`、`大小MB`、`类别`、`算法`
- `SHA256SUMS.txt`：344 行，覆盖 `algorithms/` 下全部文件（含 SA-toolkit 源码），在该目录执行 `sha256sum -c SHA256SUMS.txt` 可一次核对完
- `place_weights.py`：`python place_weights.py <提交包根目录>` 负责复制，内容相同的跳过，不同的覆盖，加 `-n` 只预览

`SA-toolkit/` 在网盘里也是完整目录（78 个文件，约 187 MB），含 `satools/` 源码和 `egs/` 下的配置脚本（`egs/asr/librispeech/local/chain/tuning/tdnnf_vq.py`、`egs/vc/libritts/local/tuning/hifigan.py`）；`satools.infer_helper.load_model()` 加载权重时会按 `task_path` 读这两个脚本，只拷 `final.pt` 和 `conf.pt` 跑不起来。

## 下载来源

### 本组自训权重（公开渠道拿不到，走网盘）

| 权重 | 大小 | 来源 |
| --- | --- | --- |
| `group_lcxzhy_f0_anonymization/models/f0_regressor_prevq.pt` | 0.6 MB | 本组自训 FrameF0。网盘：https://pan.baidu.com/s/1sRhqgldrDmKP1GRDUt0NiA 提取码 4a2d |
| `t8_speaker_anonymization/models/conv/conv_base.pt`、`conv_adv.pt`、`conv_adv_disc.pt` | 831 MB | 本组自训 WavLMConv（ID5 / ID6 / ID8）。网盘：https://pan.baidu.com/s/1sRhqgldrDmKP1GRDUt0NiA 提取码 4a2d |
| `t8_speaker_anonymization/models/ref_feats/`、`knn_refs.json` | 781 MB | 本组从 LibriTTS 245 人参考池导出的特征与清单。网盘：https://pan.baidu.com/s/1sRhqgldrDmKP1GRDUt0NiA 提取码 4a2d |

### 第三方权重（按原出处获取）

| 权重 | 大小 | 来源与版本 |
| --- | --- | --- |
| `group_lcxzhy_f0_anonymization/models/spkrec-ecapa-voxceleb/` | 85 MB | SpeechBrain `spkrec-ecapa-voxceleb`（Hugging Face 上 `speechbrain/spkrec-ecapa-voxceleb` 原版） |
| `group_lcxzhy_f0_anonymization/SA-toolkit/`（`satools/` + 两份 B6 权重） | 181 MB | Speech-Aware-Toolkit 官方发布，含 `bn_tdnnf_600h_vq_64` ASR-BN（64 MB）与 `hifigan_bn_tdnnf_600h_vq_48_v1` HiFi-GAN（124 MB），目录层级按官方原样 |
| `t8_speaker_anonymization/models/wavlm-large-hf/` | 1.2 GB | `microsoft/wavlm-large`（Hugging Face，`engine.py` 启动时把 HF 键名映射到 kNN-VC 实现） |
| `t8_speaker_anonymization/models/prematch_g_02500000.pt` | 64 MB | kNN-VC 官方仓库发布（见 `third_party/knn-vc/README.md`） |
| `t8_speaker_anonymization/models/piper_libritts/` | 75 MB | Piper 官方 voices 的 `en_US-libritts_r-medium`（`onnx` 与同名 `.onnx.json`） |
| `t8_speaker_anonymization/models/faster-whisper-medium.en/` | 1.5 GB | `Systran/faster-whisper-medium.en`（Hugging Face，faster-whisper 格式） |

拿不到第三方权重时，也可以直接取本组按层级整理好的全量一份（269 个权重文件，4.90 GB，结构见上文），网盘：https://pan.baidu.com/s/1sRhqgldrDmKP1GRDUt0NiA 提取码 4a2d。

## 放置后的目录树

```text
algorithms/group_lcxzhy_f0_anonymization/
├── models/f0_regressor_prevq.pt
├── models/spkrec-ecapa-voxceleb/
└── SA-toolkit/egs/{asr/librispeech/exp/chain/bn_tdnnf_600h_vq_64,vc/libritts/exp/hifigan_bn_tdnnf_600h_vq_48_v1}/final.pt

algorithms/t8_speaker_anonymization/
└── models/
    ├── wavlm-large-hf/
    ├── prematch_g_02500000.pt
    ├── ref_feats/
    ├── knn_refs.json
    ├── piper_libritts/
    ├── faster-whisper-medium.en/
    └── conv/conv_{base,adv,adv_disc}.pt
```

代码按相对路径找权重（`f0anon/config.py` 的 `ROOT/models`、`ROOT/SA-toolkit`；`engine.py` 的 `HERE/models`），目录名与文件名都是硬编码的，照放即可。

## 校验值

F0 部分（已核对）：

| 文件 | 字节数 | sha256 |
| --- | --- | --- |
| `models/f0_regressor_prevq.pt` | 601,093 | `fd169ccfe5bb1f83109c53308f2a45b9c230e06a94266decff5905b258a76b26` |
| `models/spkrec-ecapa-voxceleb/embedding_model.ckpt` | 83,316,686 | `0575cb64845e6b9a10db9bcb74d5ac32b326b8dc90352671d345e2ee3d0126a2` |
| `models/spkrec-ecapa-voxceleb/classifier.ckpt` | 5,534,328 | `fd9e3634fe68bd0a427c95e354c0c677374f62b3f434e45b78599950d860d535` |
| `models/spkrec-ecapa-voxceleb/hyperparams.yaml` | 1,919 | `6f78854fa04ba59e761437b76a2575d3aba5e5016de3e9b69f0c9a5077fb1a41` |
| `models/spkrec-ecapa-voxceleb/label_encoder.ckpt` | 128,619 | `e13c3a167bb4112685670ee896d20e2b565af16b3a4ceeaa8689fa4d22adb8b9` |
| `models/spkrec-ecapa-voxceleb/mean_var_norm_emb.ckpt` | 1,921 | `cd70225b05b37be64fc5a95e24395d804231d43f74b2e1e5a513db7b69b34c33` |
| `SA-toolkit/egs/asr/librispeech/exp/chain/bn_tdnnf_600h_vq_64/conf.pt` | 681 | `4e51afe9ed7d805c78e0ee834923e34addf88e025a2cc7e753ab49261dc955dc` |
| `SA-toolkit/egs/asr/librispeech/exp/chain/bn_tdnnf_600h_vq_64/final.pt` | 63,598,953 | `e7775e339464e330350a0ddadc1d965f2eeca1e79acd2163f5ce67d6829eb90a` |
| `SA-toolkit/egs/vc/libritts/exp/hifigan_bn_tdnnf_600h_vq_48_v1/final.pt` | 123,780,381 | `44816c5eb4658b4fd22914335438a359c901cfb38659e2a01a4f82a975280e9b` |

T8 部分（服务器端直接计算，260 个文件；逐文件校验值见 [t8_weights_sha256.txt](t8_weights_sha256.txt)）：

| 文件 | 字节数 | sha256 |
| --- | --- | --- |
| `conv/conv_base.pt` | 265,086,939 | `0344993b634a66e5dead3da80699aaaf5083a14d9231b9739bdaedf48fc35f44` |
| `conv/conv_adv.pt` | 302,646,040 | `64f48a3dfbaba81066a5ff77b8329b7f60ff2eee4284e563aee9b548c1adba8f` |
| `conv/conv_adv_disc.pt` | 303,056,533 | `42ff80535c257afcc2df9b1c02bce9333151241c35db085e68339c2f83135a5a` |
| `knn_refs.json` | 421,890 | `1f09144b68f7e64e5444b0d23d2b65d7323afadd4cf758e57f4fc854f0e1ea64` |
| `wavlm-large-hf/config.json` | 2,222 | `a3d8fe831aaf63d725b54a8ac36f3549cd4365c5086774b2c89cabbc6f9e129d` |
| `wavlm-large-hf/pytorch_model.bin` | 1,261,990,257 | `fdee460e529396ddb2f8c8e8ce0ad74cfb747b726bc6f612e666c7c1e1963c9d` |
| `prematch_g_02500000.pt` | 66,214,643 | `f924c7632c6eaf99004386d62293e124419e33582573552a6ae976eb88ed2dd5` |
| `piper_libritts/en_US-libritts_r-medium.onnx` | 78,580,914 | `10bb85e071d616fcf4071f369f1799d0491492ab3c5d552ec19fb548fac13195` |
| `piper_libritts/en_US-libritts_r-medium.onnx.json` | 20,123 | `b471dc60d2d8335e819c393d196d6fbf792817f40051257b269878505bc9afb3` |
| `faster-whisper-medium.en/model.bin` | 1,527,904,330 | `11b220779aea4c6f3ce9d2549c8a95ea869ed84066864b999531ef53e594fe5b` |
| `faster-whisper-medium.en/config.json` | 2,643 | `4a1848ebabe7938d9797c15a2e8e4ce1d36e6fd4a43d096ae5955257c67c7962` |
| `faster-whisper-medium.en/tokenizer.json` | 2,128,466 | `929c5252409436dce1b38a75d1abbcb5e132d170d8e324e4e04ed915fa2d22df` |
| `faster-whisper-medium.en/vocabulary.txt` | 422,309 | `ff77588746d3a2595d32ab5b69ffd7b95ce2441ac57533cb66fc3eb575a115cf` |
| `ref_feats/0.pt … 246.pt`（247 个，合计 817,928,777 字节） | 见逐文件清单 | 聚合校验：对 247 行 `路径 字节数 sha256`（按路径字典序，`\n` 连接）再取 sha256 = `160745c65833035e55b559168dca4c9970fa1256b0dac9b6667cf4fcbd7db079` |

`ref_feats` 逐个核对可用 `t8_weights_sha256.txt` 或一行命令：`cd algorithms/t8_speaker_anonymization/models && grep ' ref_feats/' ../../../docs/t8_weights_sha256.txt | awk '{print $1"  "$3}' | sha256sum -c -`。
