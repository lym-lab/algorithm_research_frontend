# A076 成员 B 第二阶段交付

本包提供简化算法、裁剪恢复、课程 HTTP 接口、方法配置和部署文件。验证结果见 verification.json。云端已部署，详见下方验证记录。

## 已验证的云端服务

2026 年 12 月 4 日，已部署至华为云 Ubuntu 22.04，systemd 服务名 a076，开机启动已启用。项目目录为 /root/a076。

健康检查为 http://119.3.211.76:8000/health，算法接口为 http://119.3.211.76:8000/process，method_id 为 a076_audio_watermark。公网健康检查、上传中间 10 秒裁剪样例、恢复全部 4096 位水印和下载结果均已实测通过，BER 为 0。记录见 public_verification.json。

成员 A 可用仓库 public 中的配置和真实样例接入本地运行的课程前端。当前接口使用 HTTP。若课程前端使用 HTTPS，需先为服务配置 HTTPS，才能完成该页面的浏览器调用。实际课程前端联调记录见仓库根目录 results/integration_test_2026-12-06。

服务器维护命令为 systemctl status a076、systemctl restart a076，日志命令为 journalctl -u a076 -n 50。以下早期部署章节保留了初始设置步骤，实际部署状态以上述记录为准。

## 第一次运行

解压后在本目录打开 PowerShell。支持 Python 3.10 及以上版本和 NumPy。

```powershell
py -m pip install -r requirements.txt
py server.py
```

在浏览器打开 http://127.0.0.1:8000/health，应看到 status 为 ok。

## 发给成员 A 的接口说明

接口为 POST http://127.0.0.1:8000/process，格式为 multipart/form-data。method_id 固定为 a076_audio_watermark，parameters 为 JSON 字符串。

嵌入操作在 parameters 中填 operation 为 embed，watermark_bits 为 4096 位水印文本。文件字段 original 上传原始 WAV。响应含带水印 WAV、配套 key.txt 和处理报告，A 需要保存密钥供之后提取。

提取操作在 parameters 中填 operation 为 extract，key_bits 为配套密钥文本。文件 original 上传原始 WAV，attacked 上传裁剪后的带水印 WAV。watermark_bits 可选，用来在提取结束后计算 BER。响应含恢复水印文本和处理报告。

文本允许换行。方法配置中的文本框上限为 8192 字符，足够粘贴 64×64 水印或密钥。

也支持直接通过 multipart 的 watermark、key 文件字段上传 TXT，供命令行使用。原始 WAV 与待提取 WAV 为 44.1 kHz、16 位、单声道 PCM。原始音频约 23.8–120 秒，初始嵌入强度固定。待提取音频应保留至少一个可正确匹配的完整嵌入段。

## 命令行提取队友样例

从 GitHub 新下载后，在当前目录先运行 py prepare_demo.py。它从仓库公开样例生成命令所需的 WAV、水印和配套密钥，保留已有文件。py verify.py 也会自动准备材料。

```powershell
py crop_extract.py extract data/original/original.wav data/cropped/marked_middle.wav crop_key.txt middle.txt --expected watermark/watermark.txt
py crop_extract.py extract data/original/original.wav data/cropped/marked_remove_start.wav crop_key.txt remove_start.txt --expected watermark/watermark.txt
```

crop_key.txt 与包内带水印音频配套。换水印时，在嵌入阶段同时保存新密钥。HTTP 的 embed 操作已自动生成密钥。

## A 如何接课程网页

public/methods/a076_audio_watermark.json 为本地配置，包含两个音频输入、操作选择、水印文本和密钥文本。将配置复制到课程 Fork，并在 public/methods/index.json 中追加文件名。public/samples/a076_audio_watermark 为真实样例，复制到前端相同位置。index.entry.json 只记录待追加的一项。

配置中的组员信息需要填写真实成员。公开部署后，将 adapter.endpoint 换成真实 HTTPS 接口地址，并让 B 设置 PUBLIC_BASE_URL，确保结果文件也使用该 HTTPS 地址。A 应在实际课程网页中完成上传、预览和下载的最后联调。

## 华为云部署

本包已提供 Dockerfile。本地验证使用真实 HTTP 请求。Docker 构建与华为云上线需在对应环境执行。

创建 Linux 服务器后，把本包上传至服务器上的项目目录。进入目录后，在有 Docker 的环境运行下面命令，其中地址需换成实际可访问地址。

```sh
docker build -t a076-service .
docker run -d --restart unless-stopped --name a076 -p 8000:8000 -e PUBLIC_BASE_URL=http://服务器公网IP:8000 -v a076-results:/app/results a076-service
```

通过 http://服务器公网IP:8000/health 检查服务。云安全组放行对应端口。课程网页使用 HTTPS 时，需通过 HTTPS 反向代理连接服务，并将 PUBLIC_BASE_URL 和方法配置改为对应的 HTTPS 地址。公网 API 已验证，地址见文档开头。

并发时仅处理一项算法任务，忙时返回 503。单次上传总量限制为 24 MB。上传的输入文件在请求结束后删除，输出保存在 results。管理员可在备份需要保留的输出后，按任务目录手动清理。用户取消浏览器等待后，已启动的计算会继续结束。

## 与论文的关系

论文为 M-Sequences and Sliding Window Based Audio Watermarking Robust Against Large-Scale Cropping Attacks，DOI 为 10.1109/TIFS.2023.3236456。

当前代码使用三层 Haar DWT、路径图 GBT、SVD 和混沌水印预处理。第一阶段增加已知奇异值间隔以维持排序。裁剪定位采用原始波形的归一化相关和 FFT 搜索，相关阈值为 0.98，系数残差筛选阈值为 0.1。m 序列使用论文给出的 13 阶多项式。

这些具体选择与论文的 DWT/GBT 特征匹配、双步长滑动策略存在差异。当前属于部分复现，参考原始 WAV 和密钥恢复水印。对匹配后提取位有错误的情况会拒绝恢复，噪声、压缩和变速条件下的能力仍需验证。样例是合成音频。

## 验证和交接

py verify.py 会重跑裁剪实验、静音和过短反例、HTTP 嵌入/提取、结果下载及错误请求，最终生成 verification.json。运行过程可能需要几分钟。

本机验证结果可以交给 A 复跑并整理实验表。云端已上线并验证。A 已完成的课程网页联调记录见仓库根目录 results/integration_test_2026-12-06 和本目录 website_tests；更多真实音频验证及拓展尝试的范围与限制见仓库根 README。汇报中应如实说明当前实现选择与验证范围。