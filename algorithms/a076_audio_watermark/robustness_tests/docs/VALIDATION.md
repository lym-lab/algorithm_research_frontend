# 上传前验证

验证日期为北京时间2026年12月25日，基础分支提交为2fe7642。算法验证环境为Python3.12.14、NumPy2.3.5，ffmpeg9.0.2与ffprobe6.0。

- 8项unittest通过，覆盖精确裁剪、截断WAV拒绝、4096位BER计算、失败状态和配置预检。
- 新目录运行scripts/run_smoke.py，实际读取仓库现有公共示例，执行嵌入并保存配套密钥，再运行T04基线和MP3 128kbps提取。
- T04基线完整恢复，BER为0；MP3条件返回extraction_failed，BER留空。两个处理调用正常结束，后者是算法局限，不是脚本异常。
- watermark.py快照及upstream_crop_extract.py与当前分支对应原文件内容一致；另两个独立副本的修改范围分别见diagnostics.patch与tolerance.patch。

上传不修改原有算法、server.py、前端、部署文件或旧实验记录；只新增robustness_tests目录。私有音频、视频、密钥、输入归档、运行日志与本机配置均排除。未重复宣称330组是本次重新运行，results_summary明确保留12月20日已验证的历史实验结果。
