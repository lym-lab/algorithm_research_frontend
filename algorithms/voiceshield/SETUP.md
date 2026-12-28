# VoiceShield 安装与样例验证

以下为 **Windows PowerShell** 复建路径。从本组提交分支根目录开始，依序完成第 1–4 节，再按[根 README 第 6 节](../../README.md#6-启动与运行)启动。执行各命令前先检查许可和网络条件，遇到错误立即停止。这里给出的是准备方法，不是全新机器已经通过验收的声明。

## 1. 建立三个同级 CPU 环境

要求：64 位 Windows、Conda、Git、`curl.exe`、Node.js 24 和 npm。建议使用本地短路径和可写临时目录。先检查 `conda env list`，下列命令只适合三个同名环境都不存在的机器，已有环境请先核实并保留，勿覆盖。三个环境必须同属一个 Conda 环境目录，不可合并安装。

```powershell
cd algorithms/voiceshield
conda --version
node --version
npm --version
foreach ($n in 'silentcipher','mimicblocker','safespeech') {
    conda create -n $n python=3.10 pip -y
    if ($LASTEXITCODE) { throw "创建失败：$n" }
    conda run --no-capture-output -n $n python -m pip install -r "envs/$n.txt"
    if ($LASTEXITCODE) { throw "依赖安装失败：$n" }
    conda run -n $n python -m pip check
    if ($LASTEXITCODE) { throw "依赖冲突：$n" }
}
```

[依赖快照](envs)针对 Windows。Ubuntu 22.04 的云端实例使用独立的 Linux CPU 依赖组合，不能照搬 Windows 的 `win32_setctime` 等包。实测部署中额外安装 `hf-xet==1.8.2` 后，三个环境的 `pip check` 均通过。此处不提供云主机镜像或完整离线安装包。

## 2. 获取固定版本源码和权重

继续在 `algorithms/voiceshield`。确认已获准使用对应的源码、音频与模型，再从 GitHub 和权重来源获取。部分脚本通过 `hf-mirror.com` 下载，使用本地记录的摘要检查，不能替代许可或上游签名。权重可按[九项清单](docs/model_inventory.json)放入精确路径；清单不包含代码、语音、特征及依赖。若对象已存在，请先核对版本，**不要覆盖原有项目、改摘要或跳过校验**。

```powershell
# A018：仅首次、projects/silentcipher 尚不存在时克隆到这里。
git clone https://github.com/sony/silentcipher.git projects/silentcipher
git -C projects/silentcipher checkout --detach c11afe0e2df73f1ac0f848e2903b8af36e6a0b10
conda run -n silentcipher python -B -X utf8 scripts/fetch_a018_min.py --44k
conda run -n silentcipher python -B -X utf8 scripts/check_a018.py
conda run -n silentcipher python -B -X utf8 learning/02_resample.py

# A002：用 silentcipher 环境的 requests 获取代码和两套权重，实际推理由 mimicblocker 环境执行。
conda run -n silentcipher python -B -X utf8 scripts/fetch_a002.py

# A010：准备标注、对应源码、许可和英文文本模型。
conda run -n safespeech python -B -X utf8 scripts/fetch_a010.py
conda run -n safespeech python -B -X utf8 scripts/fetch_a010.py LICENSE bert_vits2/LICENSE
conda run -n safespeech python -B -X utf8 scripts/a010_weights.py --repo microsoft/deberta-v3-large spm.model pytorch_model.bin
conda run -n safespeech python -B -X utf8 scripts/a010_weights.py G_0.pth
conda run -n silentcipher python -B -X utf8 scripts/model_inventory.py
```

A018 的 `--44k` 不可省略。[重采样脚本](learning/02_resample.py)读取上游 `examples/colab/test.wav`，创建旧实验台和启动检查所需的 `results/lesson02/resample_16k.wav`；与公开的自制扫频不同。A002 源码固定为 `c7b0ae79bc647ce911a50b61262d3d0906185584`；A010 固定为 `3345f42e2891d116acbb8f3c5a49bb0c7534fc6e`，见[资源子集](envs/a010-source.txt)。模型检查预期输出 `9 1619916851`。这些资源仅供运行，请勿纳入提交。

## 3. 登记 SafeSpeech 英文录音并生成特征

[LibriTTS](https://www.openslr.org/60/)（Zen 等，2019；[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)）原音与对齐标注来自上述 SafeSpeech 固定提交。保留原音，派生本地 DeBERTa 文本特征和优化音频。默认短句约 1.98 秒，长句约 9.07 秒，同一说话人。第三句可选，不是第三位说话人。

```powershell
conda run -n safespeech python -B -X utf8 scripts/check_a010.py
conda run -n safespeech python -B -X utf8 scripts/a010_features.py --sample single
conda run -n safespeech python -B -X utf8 scripts/fetch_a010.py data/LibriTTS/5339/5339_14133_000013_000000.wav
conda run -n safespeech python -B -X utf8 scripts/a010_features.py --sample long
conda run -n safespeech python -B -X utf8 scripts/a010_readiness.py
```

检查 `results/A010/single.cleaned` 与 `long.cleaned` 均存在，匹配源 WAV 及各自同名 `.bert.pt` 特征。预检可以报告未登记的其他文件，但两条默认样例和所有已登记样例都必须通过检查。推理时仅使用预训练生成器，`emb_g.weight` 缺失时按作者策略保留初始化（种子 42）。

## 4. 准备样例并做接口自检

四份 WAV 已包含在仓库中。试听表中的两组样例不需要启动后端；实时优化仍需完成前 3 节，准备运行环境、权重、标注和特征。在 `algorithms/voiceshield` 执行：

```powershell
conda run -n silentcipher python -B -X utf8 scripts/test_course_contract.py
cd ../..
```

以下路径相对仓库根目录：

| 输入 | 输出 |
|---|---|
| `public/samples/local_safespeech/input.wav` | `public/samples/local_safespeech/protected.wav` |
| `public/samples/local_safespeech/long.wav` | `public/samples/local_safespeech/long-protected.wav` |

[接口测试](scripts/test_course_contract.py)检查拒绝路径、预检和过期链接，不计作真实推理。**返回根目录后执行 [README 第 6 节](../../README.md#6-启动与运行)的构建与启动命令**。若重建前已构建，须重新运行 `npm run build`，否则启动器会检测到样例缺失或版本过旧。

## 5. 可选：添加第三条英文样本（约 3.21 秒）

```powershell
cd algorithms/voiceshield
conda run -n safespeech python -B -X utf8 scripts/fetch_a010.py data/LibriTTS/5339/5339_14134_000041_000004.wav
conda run -n safespeech python -B -X utf8 scripts/a010_features.py --sample third --source data/LibriTTS/5339/5339_14134_000041_000004.wav
conda run -n safespeech python -B -X utf8 scripts/a010_readiness.py
cd ../..
```

手动上传 `algorithms/voiceshield/projects/SafeSpeech/data/LibriTTS/5339/5339_14134_000041_000004.wav`，选择 1 步。注册不会新增前端示例卡。可扩展范围仅限已进入固定源码索引、具备对齐标注且满足采样率、长度和特征要求的英文 WAV，不支持任意录音。

## 6. 常见问题

- `422`：核对原始录音字节、是否裁剪或转码，以及采样率和时长。`400`：核对参数；只有短句能选 10 步。
- `503`：检查 Conda 环境是否同级，确认 `single`、`long` 及对应特征齐全。`504`：先核对磁盘、内存和可写缓存目录，勿连续重试长任务。
- 模型下载或摘要校验失败：保留错误，核对上游版本和权限；只重试失败步骤，勿替换为来源不明的权重。
- 除随仓库提供的四份音频外，其他本地生成的语音、`dist/`、模型、临时文件和任务输出只供本地使用。[忽略规则](../../.gitignore)是预防措施，不等同于已完成提交审查。
