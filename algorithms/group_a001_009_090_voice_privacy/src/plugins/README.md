# 插件契约（三篇共用的唯一接口）

本仓库按 `src/plugins/<slug>/adapter.py` 组织，**一篇一个适配器**，后端与前端只认这个接口。
新增一篇（a009 / a090）时不需要改 `app/`，也不需要改 `tools/evaluate.py`。

```python
class Adapter:
    slug: str                 # "a009"，出现在目录名/run 名/API 参数
    title: str                # 前端下拉框显示
    supports: set[str]        # {"protect"} / {"protect","transcribe"} / ...
    sample_rate: int          # 输出采样率

    def load(self, device: str | None = None) -> None: ...
    def fingerprint(self) -> str: ...          # 权重 sha256 + 适配器 hash + 超参
    def describe(self) -> dict: ...
    def transcribe(self, audio: Audio, engine: str = "target") -> str: ...
    def protect(self, audio: Audio, **kw) -> tuple[Audio, dict]:
        """返回 (受保护音频, 元信息)。元信息至少包含 snr_db / elapsed_s / target_text。"""
```

## 各篇状态

| slug | 论文 | 状态 | 适配器 |
| --- | --- | --- | --- |
| a001 | E2E-VGuard（NeurIPS 2025） | ✅ 已完成 | `src/plugins/a001/adapter.py` |
| a009 | Enkidu（ACM MM 2025，通用频域扰动） | ✅ 已完成（UFP 训练+实时叠加+评测） | `src/plugins/a009/adapter.py` |
| a090 | Voice Anonymization for Code-Switching（Interspeech 2025） | ⚠️ 仅论文卡（数据/ASV 阻塞） | 未实现 |

## 接入一篇的最短路径

1. 拉官方仓库到 `third_party/<name>`（照抄 `tasks.py` 里的 `upstream` 目标，换 URL 与 commit）；
2. 权重放 `checkpoints/<name>/`，在 `tools/download_weights.py` 的 `FILES` 表里加一行；
3. 写 `adapter.py`（照抄 a001 的骨架，换 `protect()` 实现）；
4. 在 `app/backend/main.py` 的 `ADAPTERS` 注册表里加一行（`/api/models` 与前端下拉框自动出现）；
5. `python tools/evaluate.py --exp paper_table`（a001）或 `python tools/evaluate_a009.py`（a009）出 run，再写 `papers/<slug>/repro.md`。

## 注意

- 三篇的**输入输出语义不同**：a001 是"加扰动、不改语义"；a090 是"整段重合成"（PESQ/SNR 无意义，要用 MOS/UTMOS）。
  `repro.md` 的指标口径必须按篇分别写，不能共用一张对齐表。
- 每篇的 `results/runs/` 目录名前缀都是 `<ts>_<sha>_<slug>_<exp>`，`make parity` 按 slug 找基线。
