# 第二阶段统一 Python 接口与模型联调

> **历史记录（第二阶段接口）**：下文数据、环境和未完成事项均对应当时的实验版本。最终状态、正式权重和现行运行方式见 [根 README](../../README.md)、[最终复现指南](../FINAL_REPRODUCTION.md) 和[最终评估](../research/stage7/STAGE7_FORMAL_EVALUATION_REPORT.md)。历史 A/B 标识分别指唐丹霖、吴涵语。

`watermark` 对外暴露以下冻结签名。CLI、Flask 和评估脚本通过 `WatermarkPipeline` 使用同一实现，`WatermarkPipeline` 的两个方法使用同一签名。

```python
def embed(input_path: str, output_path: str, watermark: str, *,
          seed: int = 42, position_mode: str = "fixed",
          checkpoint_path: str | None = None) -> dict: ...

def extract(input_path: str, bit_length: int, *,
            seed: int = 42, position_mode: str = "fixed",
            checkpoint_path: str | None = None) -> dict: ...
```

```python
from watermark import WatermarkPipeline, embed, extract

embedded = embed("input.wav", "outputs/marked.wav", "10100101")
decoded = extract("outputs/marked.wav", 8)
assert embedded["pcm16_verified"] and decoded["valid"]
assert decoded["verified_watermark"] == "10100101"

custom_baseline = WatermarkPipeline(strength=0.35)
lite = WatermarkPipeline("discretewm_lite")
# lite.extract("outputs/model_marked.wav", 8, checkpoint_path="checkpoints/stage1.pt")
```

| 协议 | 基线实现与验收边界 |
| --- | --- |
| `fixed` | 沿用 DCT-QIM 40 ms 帧与固定频带的重复码槽分配，从 WAV 采样数重建相同位置。确定性的重复嵌入满足自身嵌入、提取一致 |
| `seed` | 严格接收整数。基线位置不随种子而变，`seed_applied=false`，`position_strategy="repeating_sequential"`。第 03 节由种子选择互异帧的规则留给相应模型实现 |
| `localized` | 基线抛出 `NotImplementedError`。模型接入点把请求原样交给唐丹霖 模块 |
| 合法载荷 | 协议要求非空二进制串和正整数长度。现有 DCT-QIM 只承载 8、32 位，其他长度抛 `ValueError` |
| 默认权重 | 基线忽略 `checkpoint_path`。模型没有随仓库分发的默认权重路径，需明确指定现有权重，缺失时抛 `FileNotFoundError` |
| WAV 校验 | 严格检查 24 kHz 单声道 PCM16。创建所需输出父目录，重新读取写入的 WAV 校验采样点、格式和内容，一致后才原子替换任何旧输出 |
| 提取依据 | 仅使用实际 WAV 和接口协议参数，独立进程可以提取 |
| 错误类型 | 非法参数或容量不足为 `ValueError`，缺失输入或权重为 `FileNotFoundError`，不支持的模式为 `NotImplementedError`。依赖无法导入时为 `ImportError` |

嵌入的必填返回字段为 `output_path`、`sample_rate`、`bit_length`、`duration_sec`、`position_mode`。提取的必填字段为 `watermark`、`bit_length`、`position_mode`、`confidence`。两个结果都可 JSON 序列化。

基线提取的 `watermark` 始终是指定长度的位串，票数不足或投票一致性低的单个位置显示为 `?`。第一阶段原始 `candidate_bits`、同步标记、CRC、槽位覆盖和投票统计仍保留。基线调用方用 `valid` 判断包校验，并使用 `verified_watermark` 读取已通过校验的位串。基线的 `confidence` 和 `detected` 为空。Lite 后端可以报告模型给出的平均预测置信度，取值为 0 至 1 或空值，含义限于平均预测置信度。Lite 独立提取的 `valid`、`detected` 和 `verified_watermark` 为空，嵌入校验仅判断从落盘 WAV 恢复的位串是否与本次请求一致。

## 唐丹霖 模型接入预留

桥接导入 `discretewm_lite.api`，按冻结签名传入 `seed`、`position_mode`、`checkpoint_path`，验证模型返回字段、长度、置信度及写出的实际 WAV。FileNotFoundError 和模式错误原样体现于 Python API。HTTP 请求中权重路径由服务端环境变量 `A046_CHECKPOINT_PATH` 配置，模型或权重缺失时请求返回 503。CLI 报错时退出码为 2。通过试验替身测试了调度、标准字段、模型返回部分未知位、读盘校验及拒绝路径。

本阶段采用 v1.1 签名、返回字段及 fixed/localized 约定。唐丹霖 的真实模块、测试权重和实际推理结果待提交后联调。
