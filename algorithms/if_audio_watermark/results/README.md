# 实验记录索引

这些文件用于复核课程报告中的主要结论。批量试验使用 FMA 替代片段，网页样例使用合成 WAV。[曲目清单](tracks.json)记录 FMA 的编号、曲风、作者与授权类型。表号 t4 至 t9 指论文原表。

| 实验 | 记录 | 统计约定 |
| --- | --- | --- |
| 64×64 原式与工程对照 | [分阶段误码](control.csv)、[恢复图片](cases/) | modified 和 redecomposed 提供真实增益，仅用于诊断。blind 和 single 由保存后的 WAV 独立盲提取。 |
| 64×64 无攻击 | [单点逐曲结果](single.csv) | 选择 method=local_gain、attack=clean，合并 dev 六首和 repeat 五十四首。不要混入 fresh、其他算法或最低位清零数据。 |
| 表 4 | [单点六曲](t4_points.csv)、[论文与基线](t4_baseline.csv)、[低频版](t4_coded.csv) | 单点与低频版分别嵌入。原表 2 dB 汇总有异常，保留空值。 |
| 表 5 | [基线](t5_baseline.csv)、[逐曲](t5_points.csv)、[同步](t5_aligned.csv)、[变速](t5_tempo.csv)、[平滑](t5_smooth.csv) | 以相同的含水印文件比较不同接收器。变速、平滑使用各自最后一次复测结果。 |
| 删除与补全 | [补全汇总](t5_patterns.csv)、[另设副本](t5_extra.csv) | 对六首和十种起始位置的试验单独统计，周期删点是本地约定。 |
| 表 6 | [固定单点复验](t6.csv) | 同一输入可对应原表不同子项，按 table 和 metric 筛选。 |
| 原式 128×128 | [嵌入诊断](t7_formula.csv)、[原式读法](t7_paper.csv) | 选择原式全块和 branches，与双层工程版区分。 |
| 表 7 | [两曲逐项](t7_pairs.csv)、[附加验证](t7_more.csv)、[多曲数据](t7_songs.csv)、[嵌入失败](t7_rejected.json) | 主结果选 seed_offset=0 且 paper 非空。固定参数另验 60 首，其中 58 首成功，余下 2 首单列。 |
| 表 8 | [原接收器](t8_old.csv)、[音符](t8_music.csv)、[菱形](t8_diamond.csv)、[随机图](t8_random.csv) | 每图两首乘 13 项。相同两首在表 7、8 复用含水印 WAV。 |
| 表 9、课程扩展 | [运行时间](t9.csv)、[小载荷转码](mp3.csv) | 主机时间取三次中位数。扩展使用 12 段 6 秒音频和 16×16 图，按 frame 与 gain 区分两种接收器。 |
| 云端 | [重启测试](cloud1.json)、[独立请求](cloud2.json) | 从历史回执保留版本、UTC 时间、摘要、指标和校验信息。北京时间为 UTC 加 8 小时。 |

在项目根目录执行 `python algorithms/if_audio_watermark/audit_results.py`。脚本重算主要汇总并核对若干归档 PNG，不下载原音源，不重复施加攻击。逐项数据中 BER 默认为 0 至 1 的比例，百分数列带百分号或 percent 字样。达到指 NCC 不低于逐项论文值，接近使用减 0.02 的本地容差。全黑恢复图的余弦分母为零时保留失败标志，拒收项不可当作零误码。
