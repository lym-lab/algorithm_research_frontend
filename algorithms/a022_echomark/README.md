# EchoMark 算法实现

本目录提供 EchoMark 四层随机回声模型的离线 WAV 处理脚本。网页端采用相同结构实现，且无需 Python 服务即可运行。

```powershell
python -m pip install -r algorithms/a022_echomark/requirements.txt
python algorithms/a022_echomark/echomark.py input.wav output.wav --report report.json
```

默认参数为 100 ms 基础延迟、`alpha=1.2`、四层回声、噪声方差 `0.0005`、抖动 50 个采样点、随机种子 42。论文标称噪声方差为 `0.05`；本项目默认降低该值，以便课堂演示时保留输入语音可懂度，可通过 `--noise-variance 0.05` 复现实验强度。

本实现完成数字回声注入。论文的物理层设置还需要把保护音频通过扬声器播放，并用手机重新录制后再交给语音克隆系统。

## 论文指标与对比基线

安装扩展依赖后运行：

```powershell
.venv\Scripts\python.exe algorithms\a022_echomark\experiment.py `
  public\samples\a022_echomark\original.wav `
  outputs\a022_experiment
```

该脚本输出 SNRseg、STOI、宽带 PESQ 和相关系数，并生成以下受控条件：

- EchoMark；
- 同方差普通高斯噪声；
- 固定普通混响；
- 单层确定性回声；
- Wiener 去噪和预加重净化后的 EchoMark。

这些指标衡量输入音质与可懂度。只有提供原始参考和保护参考产生的克隆语音，才能进一步评价真正的防克隆效果。

手机重录完成后可直接加入物理评价：

```powershell
.venv\Scripts\python.exe algorithms\a022_echomark\experiment.py `
  public\samples\a022_echomark\original.wav outputs\physical `
  --rerecorded-clean demo\03_original_rerecorded.wav `
  --rerecorded-protected demo\04_echomark_rerecorded.wav
```

如果随后获得同一模型、同一目标文本生成的两段克隆语音，可再添加：

```text
--clone-clean baseline_clone.wav --clone-protected defended_clone.wav
```

## 五档延迟与重复实验

为覆盖论文报告的 25--800 ms 延迟范围，并避免单个随机种子的偶然性，可运行五档延迟、三次随机种子的受控扫描：

```powershell
.venv\Scripts\python.exe algorithms\a022_echomark\sweep.py `
  public\samples\a022_echomark\original.wav `
  outputs\a022_delay_sweep
```

输出包括 15 次实验明细、均值与标准差、五段代表音频和 STOI 趋势图。该扫描仍属于数字输入侧评价，不替代手机重录和语音克隆输出实验。
