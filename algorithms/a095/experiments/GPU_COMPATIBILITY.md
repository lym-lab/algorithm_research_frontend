# CPU 内存补丁的 GPU 兼容性审查

审查日期：2026-11-20。审查方式：**静态代码审查**。本机只有 CPU（torch 2.4.0+cpu），
尚未在 GPU 上实测；下文把“静态结论”和“待 GPU 验证项”严格分开，不把未运行的检查
写成已通过。

审查对象（A095 官方仓库副本，未纳入 git）：

| 文件 | sha256 |
| --- | --- |
| `inference_v2.py` | `d11a317eaa3c4f6340f9c229fe067c0f32fc55e880f52b9793640195e5caa95e` |
| `modules/v2/vc_wrapper.py` | `3e8e66510a21c186347aefc559abcfc713fd7eba74d8942935cd9d75beec7c07` |
| `modules/bigvgan/bigvgan.py` | `45c0f22c7bee2d1de3437293286f16afa9e646101f4f8d21271e5534130b67f0` |
| `modules/astral_quantization/default_model.py` | `5b84ce552ec4dd8a1a81dd2f1e003477186fd09253d8133dd795d030e049c170` |

## 1. 补丁逐项审查

| # | 位置 | 补丁 | 触发条件 | GPU 运行时行为 | 静态结论 |
| --- | --- | --- | --- | --- | --- |
| 1 | `inference_v2.py:38-44` | 延迟加载 BigVGAN（先把 `cfg.vocoder=None`，首次合成前实例化） | `device.type == "cpu"` | 不触发；GPU 仍在 `instantiate(cfg)` 时加载 vocoder | 无影响 |
| 2 | `inference_v2.py:52-53` | AR KV cache 长度 1536 | `device.type == "cpu"` 时 1536，否则 4096 | 仍为官方 4096 | 无影响 |
| 3 | `vc_wrapper.py:284-322` | 权重 `torch.load(..., map_location="cpu", mmap=True)` | **无条件**（CPU/GPU 都走） | 仅改变加载阶段的 I/O/内存映射；权重随后复制进模块，不改变计算与数值 | 功能上应兼容；需 GPU 实测确认 |
| 4 | `vc_wrapper.py:338-344` | `_release_content_extractors()` 释放 HuBERT/ASTRAL | 调用点 `device.type == "cpu"` | 不触发 | 无影响 |
| 5 | `vc_wrapper.py:346-352` | `_ensure_vocoder()` 延迟实例化 | 仅在 `vocoder is None` 时执行；GPU 路径 vocoder 非 None | 不触发 | 无影响 |
| 6 | `vc_wrapper.py:678-684, 702-707, 720-726, 754-759` | 最后一个 chunk 后释放 AR / CFM 并 `malloc_trim` | `device.type == "cpu"`（另有 `is_last_chunk`） | 不触发 | 无影响 |
| 7 | `astral_quantization/default_model.py:29-33` | HuBERT 以 bfloat16 + `low_cpu_mem_usage` 加载 | `not torch.cuda.is_available()` | CUDA 可用时不触发；仍按官方方式以 fp32 加载、推理时依赖 autocast fp16 | 无影响 |
| 8 | `astral_quantization/default_model.py:72-73` | bf16 隐状态转 float32 | 运行时 `dtype == bfloat16` 才转 | CUDA fp16 下为 no-op | 无影响 |
| 9 | `bigvgan/bigvgan.py:481-484` | 权重 `mmap=True` | `str(map_location).startswith("cpu")`；该函数默认 `map_location="cpu"`，**GPU 运行也会命中** | 只在加载阶段使用 mmap，随后 `.to(cuda)`；不改变模型数值 | 功能上应兼容（Linux + zip 格式 checkpoint）；需 GPU 实测确认 |

未改动的 GPU 关键路径（供对照）：

- 设备选择仍是 `cuda > mps > cpu`，CUDA dtype 仍为 `float16`（`inference_v2.py:17-25`）；
- `setup_ar_caches(..., dtype=dtype, device=device)` 仍传实际 device；
- CFM/AR/BigVGAN 的前向代码、`torch.autocast` 设置、Projected CFG 更新均未修改；
- 实验脚本在 `--device cpu` 时注入 `CUDA_VISIBLE_DEVICES=""`，在 `--device cuda` 时
  不修改可见性；请求 `cuda` 但实际不可用会在 `infer_entry.py` 中直接报错退出，不会静默退回 CPU。

## 2. 需要 GPU 实测确认的点

1. **mmap 加载**：确认 `torch.load(mmap=True)` 对官方 `.pth/.pt` 在目标机器（Linux）
   可正常加载；若文件不是 zip 格式或平台不支持，会在启动时报错（不会静默出错）。
   如出现问题，应把 `mmap=True` 收紧为 `device.type == "cpu"` 后再加载，而不是关闭补丁。
2. **显存峰值**：单条 2–5 秒语音、30 步、batch=1 下的 `nvidia-smi` 峰值；
   AR cache 在 GPU 使用 4096，需确认显存足够（官方默认值，理论不变）。
3. **数值一致性**：同一 source/AR 参考/seed 下，GPU fp16 输出与 CPU fp32 不可能逐位一致；
   应比较 CAM++、WER、时长比是否在合理范围，并确认无 NaN/爆音。
4. **离线缓存**：实验 runner 强制 `HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`。
   GPU 机器必须预先准备 `HF_HOME` 下的 HuBERT/BigVGAN/ASTRAL 权重，否则会在加载时失败；
   这不是 GPU 补丁问题，但会阻断正式实验。
5. **BigVGAN CUDA kernel**：`use_cuda_kernel` 保持官方默认（关闭）；本框架未启用自定义
   CUDA 扩展，避免引入额外编译依赖。
6. **ffmpeg**：官方流式分支用 pydub 导出 MP3，GPU 机器同样需要 `ffmpeg`；批量 runner
   会把 venv `bin` 前置到 `PATH`（依赖 `imageio-ffmpeg` 提供的二进制）。

## 3. GPU 上手检查清单

```bash
# 0) 环境
nvidia-smi
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"

# 1) 单条冒烟（任选一条已准备样本，路径以 manifest 为准）
cd experiments
../.venv/bin/python -m a095_experiments.cli run \
  --device cuda --limit 1 --methods smooth21 --steps 30 --run-id gpu_smoke

# 2) 检查 meta 中的设备与 dtype
cat ../work/experiments/results/gpu_smoke/meta/*.json | grep -E 'device|dtype|cuda_device'

# 3) 与 CPU pilot 的同配置结果对比 CAM++/WER/时长比，并记录显存峰值
```

只有完成上述步骤后，才能在 README/报告中写“GPU 已验证”。当前状态：**未实测**。
