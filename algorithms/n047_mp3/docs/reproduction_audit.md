# N047 复现核查

## 固定上游与环境

- 本地初始工作目录为空。课程接口规范和课程 PPT 以任务消息所列要求为准，目录中未提供独立文件。
- 官方代码克隆于 `upstream/MP3tamperdetection`，commit 为 `2a9cbea112dc0a1915bd1831d9b35612bcfdf4f5`。审计阶段上游工作树干净。 [论文作者仓库](https://github.com/SalmaMasmoudi/MP3tamperdetection/tree/2a9cbea112dc0a1915bd1831d9b35612bcfdf4f5)
- 本机有 Windows、Python 3.14、FFmpeg 9.0.1、FFprobe、Git 和 OpenSSH。PATH 及常见安装目录中未发现 MATLAB、Octave 或 Docker。WSL 无已安装发行版。GNU Octave 8.4.0 的项目内便携包下载尝试于 180 秒超时，未获得完整包。Octave 二进制 I/O 文档列出的原生类型以整字节为单位，原代码的 `ubit1` 读写需先验证或用显式 MSB-first 拆包和打包替换。 [Octave 二进制 I/O](https://docs.octave.org/latest/Binary-I_002fO.html)
- 已建立 `.venv` 并安装 Web 服务所需依赖。ECS 已通过 SSH 接入，实测 Ubuntu 24.04.4、x86_64、2 vCPU、3.3 GiB 内存、34 GiB 根盘可用空间。Octave 8.4.0 和 FFmpeg 6.1.1 在 `/opt/n047/runtime` 局部解包运行。 [云端接入步骤](cloud_ssh.md)

## 论文证据

Masmoudi、Charfeddine 与 Ben Amar，*Multimedia Tools and Applications* 83，64637–64662，2024，DOI `10.1007/s11042-024-18202-2`。初查使用 Springer 和 ResearchGate 预览，现已核对用户提供的 26 页全文。最终负载是每帧 `main_data_begin`，候选位限 big values 的 `region2`。已补做独立的重压缩校准、嵌入和原样特征回验。同步参数、码位选择细节及原始实验对照仍有缺口。 [全文核对](paper_fulltext_review.md) · [Springer 论文页面](https://link.springer.com/article/10.1007/s11042-024-18202-2)

图 1 展示 MP3 的 big values、count1 和 rzero 分区。图 2、图 4 和算法 1 展示用原始侧信息构造水印，接收端恢复水印特征与重新提取的特征，计算 BER，另以 NC 和校准处理对齐。图 4 表示 BER 超过阈值视为内容改变，算法 1 中的分支比较方向与该图存在表面冲突。图 5、图 6 和算法 2、3 展示逐帧侧信息差值和二次压缩定位，图 6 将该实验设置中的双压缩帧标为完好、单压缩帧标为篡改。这一标签需要结合论文的处理链和样本构造解释。算法 2/3 印刷的循环方向与从第一帧开始正向遍历冲突，算法 2 还引用未初始化的 `j`。图 7–11 包括 ODG、NC、重压缩和常见音频处理的实验。 [论文图 4](https://www.researchgate.net/figure/Watermark-detection-and-integrity-verification-process-of-the-proposed-scheme_fig1_377465777) · [定位流程图](https://www.researchgate.net/figure/Tamper-detection-process_fig3_377465777)

## MATLAB 调用与文件流

| 入口 | 输入与输出 | 调用及读写 | 核查结论 |
| --- | --- | --- | --- |
| `detect_region` | MP3 路径和四个矩阵，返回 big values 候选位、偏移、帧统计等 | 打开 MP3，加载 `freq_inv`。调用 `fill_D`、`fill_windows` 和 MP3 头、scalefactor、Huffman 辅助函数。写入工作目录 `data.mat` | D1–D4 在候选过滤处均为注释。候选偏移使用表最大码长，可能跨越实际码字。bit reservoir 分支删除 `x` 中的物理头和侧信息，候选偏移坐标和原文件 `x1` 无显式映射 |
| `insertion_feature` | MP3 路径、位数组、输出路径、水印、C，返回写后位数组、位置和原负载 | 从 `data.mat` 加载候选偏移，直接覆盖候选位，调用 `Openmp3Write`，再次保存 `data.mat` | 缺写入打开函数且无关闭句柄，`tab_len_frame` 从未由上游保存至该 MAT 文件。C 仅在调试输出或注释中使用，候选容量及越界缺少校验 |
| `Extractfeatures` | MP3 路径，签名只返回 `main_data_begin` | 依赖并覆盖 `data.mat`，读取 MP3，加载 `freq_inv`，走侧信息及 Huffman 解析 | `main_data_begin` 追加的是数据起点变量 `i`。若干侧信息字段被累计到局部特征数组，函数既不返回这些数组，也未将它们写入 MAT |
| `Parameter_extractor` | MP3 路径，返回 PCM、采样率、比特率、MDCT 数据 | 读取 MP3、加载 `freq_inv`，侧信息/Huffman 解析后，依次重建量化谱、重排序、立体声、反混叠、IMDCT、频率反转、滤波器组和 PCM | 作者仓库附带的 MATLAB 解码器衍生实现，代码标明 Ahmed Hassan 的版权和再分发条件 |
| `decoder` | MP3 路径，返回样本和采样率 | 类似 `Parameter_extractor` 的 PCM 路径，使用同一组位流/MDCT 组件 | 原实现中单声道分支空缺 |
| `distance` | 两组 MDCT 矩阵，返回 D1–D4 | 截到共同长度，跳过首列、相减、按 576 系数分行，无文件 I/O | 输出为系数差，尚无入口将其接到生效的选位约束 |
| `MP3_double_encoding_detector` | MP3、LAME 路径及绘图开关，返回整文件双压缩结果、码率估计及距离 | 调用 `Parameter_extractor`，解码成 WAV 后剪 10 个 PCM 样本，尝试取未量化 MDCT，重用旧量化模式，比较直方图 | 缺 `DecompressAudio`、`Extract_MDCT_unquantized`、`Distances`、`bitrate_classification` 和 `knn_training_data.mat`。使用废弃 `wavread/wavwrite`，有固定临时名。该函数没有调用水印路径，也没有逐帧结果 |
| `mp3read` / `mp3write` | MP3 读为 PCM / PCM 编码为 MP3 | 调用 `mysystem` 及外部 MP3 工具，或尝试调用 `popenr/popenw`。写读临时 WAV | `.exe`、`.dll`、`.mexmac` 有平台限制，Linux 需要本地系统二进制或 FFmpeg 替换及输出核查 |
| `mesure_ODG2` | 两段 PCM，返回 ODG | 调用 `PQ_*` 这组感知音质函数 | 需要用已知输入单独验证后再与论文 ODG 比较 |

相关辅助函数包括 `bit_conv`、`bit_rate_check`、`frequency_check`、`scsfi_expander`、`scale_compress2slens`、`scale_length_selec`、`scalefac_range`、`huffman_tables`、`huffman_parser`、`count1_parser`、`requantizer`、`reorder_spectrum`、`stereo_processing`、`alias_reduction`、`IMDCT`、`filterbank`、`fill_D` 和 `fill_windows`。它们处理位流、解码参数、逆变换和查表，输入输出随对应 MATLAB 入口传递。 `freq_inv.mat` 已随上游提交，文件头确认是 MATLAB 5.0 MAT 文件。 `data.mat` 是运行产生的中间状态，仓库内无初始版本。 `tab_len_frame` 是输出变量和期望的 MAT 键，未找到独立同名文件。

## 实测与待核对

`ffmpeg -v error -xerror -i <input> -f null -` 已分别用于作者仓库的 `classic15.mp3` 和 `classic15_dec.mp3`，两条命令退出码均为 0。这两份文件的解码检查只确认样例可读。后者的水印状态、生成命令及对应标签待确认。尚无作者端到端结果可用来做移植对照。

在 ECS 运行 `octave-cli -qf --eval "detect_region('classic15.mp3',[],[],[],[])"`，确认原 `fread(...,'ubit1')` 在 Octave 8.4.0 编码入口失败。同一环境读出的 `freq_inv` 为 4×576 数组。在上游临时副本，仅把读取换成 `fread(fid,Inf,'*uint8')` 后按位 8 到 1 展开。用 FFmpeg 从 `classic15.mp3` 编码 0.25 秒短片，再跑 `detect_region` 成功得到候选偏移，MAT 只含 `index_bg_region`、`bg_region`、`indice1`、`x`，进一步确认 `tab_len_frame` 缺失于文件。 [Octave 实测记录](../results/octave_probe.txt)

项目原型用显式字节定位和独立的 reservoir 映射替换破坏性位数组操作，以请求内对象替换 MAT 交换。作者查表数据保留在本地固定 commit，写入、登记、验证和 Web 均可执行。已在两种保护实验中补充论文校准。已补写[图 18 独立实验](figure18.md)，4 份原样文件重建后水印可读。复查作者公开仓库未取得完整重同步代码，单/双压缩判别及逐位等价性仍待验证。参见[算法 2 阈值对照和独立同步方案](paper_sync_experiment.md)。上游没有仓库级许可证，公开交付使用固定 commit 的取源步骤保留溯源。 [方法与限制](method.md)

## 上游写入、特征与感知质量实测

[作者函数与独立解析器对照](author_validation.md)使用原函数和临时 I/O 兼容层。原偏移直接写入 x1 会改坏两个帧头，即使 FFmpeg 退出成功仍丢失采样。映射到 region2 符号位后结构完整。作者输出与按删头后的数组下标计算结果逐帧吻合，不能直接将其视为 9 位回指。
