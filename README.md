# 1120241254 刘仲朝：Anti-Reference——参考式生成图像的即时主动防御

## 1. 小组与项目

| 信息 | 本组填写 |
| --- | --- |
| 组号 | 1120241254（组号未分配，填学号） |
| 选题名称 | T004 Anti-Reference：参考式生成的通用即时防御（困难题） |
| 成员 | 刘仲朝（GitHub：lllzzzccc23，复现与平台接入均为本人完成） |
| 方法 ID | `liu_anti_reference` |
| 本组仓库与提交分支 | 见本页仓库地址，分支 `liu_submission` |

这个方法防的是参考图被滥用。比如别人存了你发出去的自拍，拿去喂给 IP-Adapter、AnimateAnyone 这类参考式生成方法，就能批量做出你的换脸内容。做法是在发图之前给图片加一层看不见的对抗噪声：图看着没变，但再拿它当参考图去生成，结果会明显失真。方法只处理图像素材。保护方式有两种，PGD 慢（一张约 9 分钟）但效果最强，ANE 训练好之后一张只要 0.06 秒。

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
| 加分项：社交平台二次压缩实验与强压缩增强改进 | 已完成 | `bonus_wechat.py`、`pgd_attack.py --harsh`，结果见 `docs/experiments.md` 第 7 节 |

改动说明：官方代码没有开源，所以没有 baseline 可改，仓库里的代码都是自己按论文写的。为了在 CPU 上能跑动，目标模型换成了 tiny-stable-diffusion，条件模块用的是同原理的轻量代理，训练数据是程序生成的图片。和论文的逐项差异及原因见 `docs/experiments.md` 第 3 节的对照表。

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
- 依赖文件：`algorithms/liu_anti_reference/requirements.txt`（含接口服务依赖）。
- 权重：ANE 权重 `outputs/ane.pt`（约 82 MB）不随仓库提交。两种获取方式：① 百度网盘下载：https://pan.baidu.com/s/1hGP3LjpJEEb01862hVASbA （提取码 `g583`），下载后放到 `algorithms/liu_anti_reference/outputs/ane.pt`；② 运行 `train_ane.py` 训练 300 步自行得到（CPU 约 16 分钟）。PGD 模式不需要任何权重。首次运行脚本会自动从 HuggingFace 下载 tiny-stable-diffusion（约几百 MB，国内可设 `HF_ENDPOINT=https://hf-mirror.com`）。

安装（在 `algorithms/liu_anti_reference/` 下）：

```bash
pip install -r requirements.txt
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

不走前端也可以直接跑：`live_demo.py` 一分钟左右演示完整流程并保存结果图；`demo.py` 用来生成报告里的对比图。

## 7. 样例与实际结果

两组样例均为 PGD 模式（300 步、l∞=0.05）的真实输出：

| 样例 | 输入 | 输出 | 参数 | 观察重点 |
| --- | --- | --- | --- | --- |
| 合成人脸样例 1 | [input_1.png](public/samples/liu_anti_reference/input_1.png) | [output_1.png](public/samples/liu_anti_reference/output_1.png) | mode=pgd, strength=0.05 | 两图肉眼无差别（PSNR 35.8 dB），但参考生成结果特征距离 0.995 |
| 合成人脸样例 2 | [input_2.png](public/samples/liu_anti_reference/input_2.png) | [output_2.png](public/samples/liu_anti_reference/output_2.png) | mode=pgd, strength=0.05 | 同上，可对照看噪声随输入变化 |

4 张测试图的平均结果：PGD 每张 536 秒，PSNR 35.80，SSIM 0.993，攻击特征距离 0.995；ANE 每张 0.057 秒，PSNR 44.18，攻击特征距离 0.994。ANE 比 PGD 快约 9400 倍，攻击效果基本持平。另外把保护后的图做 JPEG 压缩、裁剪缩放、加噪、变色之后再测，攻击效果都还能保持 99% 以上。每张图的详细数据在 `docs/experiments.md` 第 4 节。

加分项探索：针对论文没讨论的社交平台二次压缩场景（微信级 JPEG q=50、多次转发、缩放压缩），用真实 JPEG 做了 7 种条件的定量实验，发现噪声被抹掉 86% 但演示尺度下防御不失效的现象，给出机理分析（噪声存活率 0.144，小模型太脆弱导致 featDist 饱和），并用在优化链路加入强压缩增强的改进方案把噪声存活率提升到 0.224（+56%），不可见性不变。详见 `docs/experiments.md` 第 7 节。

## 8. 验证与已知限制

- 已做验证：`npm test` 和 `npm run build` 都通过；接口用自己的图片完整跑通过一次，上传、参数传递、结果预览和下载都正常；四种图像变换后的鲁棒性也都测过。
- 接口状态：已部署到华为云 ECS（2 vCPU/4GB，Ubuntu 24.04），接口地址 `http://1.92.114.238:8300/process`，与 `public/methods/liu_anti_reference.json` 的 `adapter.endpoint` 一致，部署当天已用样例图实测通过（ANE 模式 PSNR 44.18 dB、攻击特征距离 0.99）。本地也可以跑：`server.py` 默认监听 127.0.0.1。部署步骤见 `docs/deploy_huawei.md`。验收结束后服务器会释放，接口随之失效。
- 取消与清理：前端取消只会中断等待，服务端这次处理会跑完；结果文件留在 `server_files/` 下，需手动清理。
- 已知限制：
  - 目标模型用的是 tiny-stable-diffusion（143 万参数），比论文的 SD1.5 小很多，攻击特征距离接近 1.0 有演示尺度的因素，不能直接当成真实人像模型上的数值。要对齐论文规模需换 SD1.5 和真实 ReferenceNet 权重，做法写在 `docs/experiments.md` 第 5 节。
  - 条件模块是复现注入机理的轻量代理，不含真实 IP-Adapter/ReferenceNet 权重。
  - 训练数据是程序生成的图片，没有使用论文的 LAION/CelebA/TikTok。
  - PGD 模式比较慢，CPU 上约 9 分钟一张，着急就用 ANE。
  - ANE 权重没有提交，要按第 6 节先跑训练。

## 9. 附加文档

- [复现实验报告（方法、实验、差距分析）](docs/experiments.md)
- [华为云部署指南](docs/deploy_huawei.md)
- [算法代码目录](algorithms/liu_anti_reference/)
- [方法配置文件](public/methods/liu_anti_reference.json)
