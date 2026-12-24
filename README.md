## 小组成员

朱芝瑶1283+刘思涵3469

## 模型权重下载

模型权重不提交到 Git，可从百度网盘下载：

- 文件名：`speaker_anonymization_weights.tar`
- 大小：约 1.5 GB
- 链接：<https://pan.baidu.com/s/154pdUqhrw06cujLc6IgvQQ>
- 提取码：`573g`
- SHA256：`9252d9e6383cd23bb54fffff9d338d1887936c9792af07653b3582a0b512410`

下载后解压到算法目录的 `models/` 下：

```bash
cd algorithms/gan_speaker_anonymization
mkdir -p models
tar -xf speaker_anonymization_weights.tar -C models
```

## 环境与启动

使用 Python 3.10、CUDA 11.4 和 Conda 环境 `gan-anon`：

```bash
source /data/miniconda3/etc/profile.d/conda.sh
conda activate gan-anon

export HF_ENDPOINT=https://hf-mirror.com
uvicorn api.app:app --host 0.0.0.0 --port 80
```

本机接口地址：

```text
http://127.0.0.1/docs
```

调用示例：

```bash
curl -X POST http://127.0.0.1/api/anonymize \
  -F input_file=@input.wav \
  -F parameters='{}'
```

## 评测说明

当前批量评测使用 9 条可辨认真实语音样本，参考词共 47 个，累计编辑距离为 10，全局词错误率为 `0.2128`，样本平均词错误率为 `0.1995`，其中 5 条样本词错误率为 0。

原始语音与匿名语音的说话人向量余弦相似度均值为 `0.475859`，余弦距离约为 `0.524141`。这些结果是 Whisper 词错误率和说话人向量相似度代理指标，不等同于正式 EER、GVD 或 MOS 评测。

## 提交范围

Git 中包含算法源码、接口、前端页面、评测脚本、方法配置和必要样例。模型权重、原始数据集、生成音频、压缩包、日志、缓存和备份文件不提交。
