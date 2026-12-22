# 1120241254 刘仲朝：Anti-Reference——参考式生成图像的即时主动防御

## 1. 小组与项目

| 信息 | 本组填写 |
| --- | --- |
| 组号 | 1120241254（组号未分配，填学号） |
| 选题名称 | T004 Anti-Reference：参考式生成的通用即时防御（困难题） |
| 成员 | 刘仲朝（GitHub：lllzzzccc23，复现与平台接入均为本人完成） |
| 方法 ID | `liu_anti_reference` |
| 本组仓库与提交分支 | 见本页仓库地址，分支 `liu_submission` |

本方法解决的是参考图被滥用的问题：别人拿你发出去的社交照片当参考图，用 IP-Adapter、AnimateAnyone 这类方法生成以假乱真的内容。我们在发图前给图片加一层人眼几乎看不出来的对抗噪声，别人再用这张图做参考时，生成结果会出现明显偏差。图片、音频、视频素材中本方法只处理图像，目标是"保护效果强"和"速度够快"两头都占：慢速 PGD 模式效果最强，ANE 模式一次前向 0.06 秒出结果。

## 2. 论文与代码来源

- 论文：Song et al., *Anti-Reference: Universal and Immediate Defense Against Reference-Based Generation*, arXiv:2412.05980（2024），https://arxiv.org/abs/2412.05980
- baseline：官方仓库 https://github.com/songyiren725/AntiReference ，截至目前只有占位 README、代码未开源，所以本组按论文方法自行复现，未使用其代码。
- 本组算法代码：`algorithms/liu_anti_reference/`（本次提交分支内）。
- 第三方依赖：PyTorch（BSD）、HuggingFace diffusers（Apache-2.0）；演示目标模型 `hf-internal-testing/tiny-stable-diffusion-torch` 是 HuggingFace 的测试用小模型，仅作为 CPU 可跑的扩散模型占位，论文原实验用的是 SD1.5。攻击思路参考 AdvDM / Anti-DreamBooth，引用见 `docs/experiments.md` 参考文献。

## 3. 本组实现内容

| 功能 | 完成状态 | 实现位置与验证方式 |
| --- | --- | --- |
| 统一对抗损失（扩散损失 + 4 个条件模块损失 + 正则） | 已完成 | `algorithms/liu_anti_reference/src/losses.py`、`src/attack.py` |
| PGD 迭代保护（300 步，l∞=0.05） | 已完成 | `src/pgd.py`，入口 `pgd_attack.py` |
| ANE 对抗噪声编码器（DiT-S/8 结构）与两阶段训练 | 已完成 | `src/ane.py`，入口 `train_ane.py` |
| 可微数据增强（JPEG/裁剪/加噪/色变） | 已完成 | `src/augment.py`，鲁棒性结果见 `docs/experiments.md` |
| 条件模块代理（IP-Adapter 与 ReferenceNet 两条注入路线） | 已完成 | `src/proxies.py` |
| 定量评估（PSNR/SSIM/重构偏差/特征距离/耗时） | 已完成 | `evaluate.py` |
| 平台 HTTP 接口 | 已完成 | `server.py` |
| 输入输出样例 | 已完成 | `public/samples/liu_anti_reference/` |

对"baseline"的主要改动说明：官方未开源，无 baseline 可改；全部代码为本组按论文撰写。为在 CPU 上跑通，目标模型换成 tiny-stable-diffusion、条件模块用同机理的轻量代理、训练数据用程序合成图片，具体的差异和理由在 `docs/experiments.md` 第 3 节有一张对照表。

## 4. 输入、输出与参数

| 输入字段 | 素材类型与格式 | 必填 | 限制与说明 |
| --- | --- | --- | --- |
| `input_file` | 图像，PNG/JPEG | 是 | 单张不超过 10 MB；服务端统一缩放到 128×128 处理 |

| 参数字段 | 类型 | 默认值与范围 | 作用 |
| --- | --- | --- | --- |
| `mode` | select | 默认 `ane`，可选 `ane`/`pgd` | ANE 即时保护（约 0.06 s/张，需先训练权重）；PGD 迭代优化（约 9 分钟/张，不依赖权重） |
| `strength` | number | 默认 0.05，范围 0.01–0.1 | 噪声 l∞ 上限，0.05≈13/255，视觉基本不可见；越大攻击越强、PSNR 越低 |
| `jpeg_test` | boolean | 默认 false | 开启后报告里多一项 JPEG(q=70) 压缩后的攻击保持率 |

| 输出 | 文件类型 | 含义 |
| --- | --- | --- |
| `protected.png` | PNG | 加噪后的保护图像 |
| `report.json` | JSON | 耗时、PSNR、噪声幅值、攻击效果（重构偏差/特征距离）、可选 JPEG 保持率 |

## 5. 环境与安装

- 已验证环境：Windows 11，Python 3.13.5，torch 2.15.0+cpu，diffusers 0.43.0。
- 硬件：纯 CPU 即可（PGD 模式约 536 s/张，ANE 训练约 16 分钟）；内存 8 GB 以上。有 GPU 可换 SD1.5 目标模型对齐论文全规模实验。
- 依赖文件：`algorithms/liu_anti_reference/requirements.txt`；接口服务另需 `fastapi uvicorn pillow python-multipart`。
- 权重：ANE 权重 `outputs/ane.pt`（约 82 MB）不随仓库提交，运行 `train_ane.py` 训练 300 步即可得到；PGD 模式不需要任何权重。首次运行脚本会自动从 HuggingFace 下载 tiny-stable-diffusion（约几百 MB，国内可设 `HF_ENDPOINT=https://hf-mirror.com`）。

安装（在 `algorithms/liu_anti_reference/` 下）：

```bash
pip install -r requirements.txt
pip install fastapi uvicorn pillow python-multipart
```

## 6. 启动与运行

1. 启动算法服务（在 `algorithms/liu_anti_reference/` 下）：

   ```bash
   python train_ane.py     # 一次性，训练 ANE 权重，CPU 约 16 分钟；只用 PGD 模式可跳过
   python server.py        # 监听 http://127.0.0.1:8300/process，与方法配置中的 adapter 一致
   ```

2. 前端（仓库根目录）：`npm install` 后 `npm run dev`，打开页面在方法集合里找"Anti-Reference：图像主动防御"。
3. 第一次运行：上传 `public/samples/liu_anti_reference/input_1.png`（或任意自己的照片），`mode` 选 `pgd`、`strength` 保持 0.05，提交后等待约 9 分钟（ANE 模式秒出）。
4. 结果：页面直接预览 `protected.png` 并可下载 `report.json`；服务端文件存在 `algorithms/liu_anti_reference/server_files/`，确认结果后可以整个删掉该目录清理。

算法配置文件：`public/methods/liu_anti_reference.json`。

离线入口（不经过前端）：`live_demo.py` 一分钟内跑完"生成新图→ANE 保护→攻击效果→JPEG 测试"全流程并出图；`demo.py` 生成报告用可视化。

## 7. 样例与实际结果

两组样例均为 PGD 模式（300 步、l∞=0.05）的真实输出：

| 样例 | 输入 | 输出 | 参数 | 观察重点 |
| --- | --- | --- | --- | --- |
| 合成人脸样例 1 | [input_1.png](public/samples/liu_anti_reference/input_1.png) | [output_1.png](public/samples/liu_anti_reference/output_1.png) | mode=pgd, strength=0.05 | 两图肉眼无差别（PSNR 35.8 dB），但参考生成结果特征距离 0.995 |
| 合成人脸样例 2 | [input_2.png](public/samples/liu_anti_reference/input_2.png) | [output_2.png](public/samples/liu_anti_reference/output_2.png) | mode=pgd, strength=0.05 | 同上，可对照看噪声随输入变化 |

4 张测试图的平均指标：PGD 536 s/张、PSNR 35.80、SSIM 0.993、攻击特征距离 0.995；ANE 0.057 s/张、PSNR 44.18、攻击特征距离 0.994，提速约 9400 倍而效果持平。JPEG(q=70)、裁剪缩放、高斯噪声、颜色抖动四种变换后攻击保持率均大于 99%。逐图数据和训练日志见 `docs/experiments.md` 第 4 节。

## 8. 验证与已知限制

- 已做验证：`npm test`、`npm run build` 通过；用自己的文件走完整接口流程（multipart 上传 + parameters JSON 解析 + artifacts 下载）；鲁棒性四种变换均测过。
- 接口状态：本地接口，随 `server.py` 启动可用，仅限本机访问（127.0.0.1）。
- 取消与清理：前端取消只会中断等待，服务端这次处理会跑完；结果文件留在 `server_files/` 下，需手动清理。
- 已知限制：
  - 演示目标是 tiny-stable-diffusion（143 万参数），比论文的 SD1.5 小得多，攻击特征距离接近 1.0 属于演示尺度现象，不代表真实人像模型上的数值；扩展到 SD1.5 + 真实 ReferenceNet 权重的路径写在 `docs/experiments.md` 第 5 节。
  - 条件模块是复现注入机理的轻量代理，不含真实 IP-Adapter/ReferenceNet 权重。
  - 训练数据为程序合成图片，未使用论文的 LAION/CelebA/TikTok。
  - PGD 模式较慢（CPU 约 9 分钟/张），急用选 ANE。
  - ANE 权重未提交，需要按第 6 节先训练。

## 9. 附加文档

- [复现实验报告（方法、实验、差距分析）](docs/experiments.md)
- [算法代码目录](algorithms/liu_anti_reference/)
- [方法配置文件](public/methods/liu_anti_reference.json)
