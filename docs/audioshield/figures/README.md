# A103 离线评测图

`asr_privacy_nisqa.png` 由 [`scripts/make_a103_figure.py`](../../../scripts/make_a103_figure.py)
读取 [`docs/audioshield/result_audit.json`](../result_audit.json) 生成，未手工改动数值。

- 数据来源：队友离线 VCTK 2,000 条评测记录（`generated_at_utc: 2026-12-05`），华为云 ECS 部署复核（2026-12-22）未重跑该离线评测。
- 左图：Whisper-large-v3 在三种条件下的 PSR、Mean CER、Mean WER；ASR 有效条数为原音 1,999、官方预训练 1,623、本组重训 796（各 2,000 条）。
- 右图：NISQA 均值与 95% CI（全量 2,000 条）。

| 文件 | 大小 | SHA-256 |
| --- | ---: | --- |
| `asr_privacy_nisqa.png` | 142,090 B | `d4728f18469b8eb66c70a4c9ddf5fbe74b0d0c34a85e4dc7f62b2e5ca0724716` |
| `../result_audit.json` | 2,567 B | `359d3a117c6c4b3487cb27f9ae49ec79f00efd18f4c836fceb2d80529ce92a38` |

重新生成（仓库根目录，需要 Python 3 与 matplotlib）：

```bash
python3 scripts/make_a103_figure.py
sha256sum docs/audioshield/figures/asr_privacy_nisqa.png
```
