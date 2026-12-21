# Windows 零基础运行

## 1. 找到项目

在资源管理器打开 `本组 Fork 的本地克隆目录`。这是正式代码目录；不要在 Anaconda base 安装项目依赖。

## 2. 检查服务是否已经运行

浏览器打开 http://127.0.0.1:8000/healthz ，若能看到 status 为 ok，再打开 http://127.0.0.1:5173/ 。两者都可访问时直接使用。电脑重启后服务需要重新启动。

## 3. 启动

双击 start_backend.bat；再双击 start_frontend.bat。保持两个终端窗口打开。前端固定端口 5173，后端固定端口 8000。如端口被占用，先确认已有服务能否访问，不要反复启动。需要看清报错时，在此目录地址栏输入 cmd 打开普通命令提示符，再输入脚本名运行。

## 4. 运行真实语音

网页选「语音离散量化水印」→「用样例试一试」。默认 8 位 10100101，也可填 32 位 00000000101001011111000011000011。点「开始处理」，试听并下载含水印 WAV。下载后切换「提取已有水印」，重新选择刚下载的文件，匹配 8/32 位、步长保持 0.28，运行后应看到通过校验的结果。不要上传原始文件来验证嵌入结果。

「嵌入并测试失真」会提供原音、含水印、失真音频和 JSON。MP3 或起点裁剪后不能保证恢复；报告中的失败是实验结果。

## 5. 测试

在普通 CMD 中运行 run_tests.bat。应看到 Python 48 项（当前可选 PESQ 跳过 1 项）、前端 6 项和 Vite 构建成功。测试结果以实际输出为准。关闭服务可在对应终端按 Ctrl+C。

## 6. PyCharm

打开 repository 文件夹。进入 Settings → Project → Python Interpreter → Add Interpreter → Existing，选择 `<项目虚拟环境>\Scripts\python.exe`。不要选择 base，不要另建项目内环境。运行 service.py 时工作目录选择 `repository\algorithms\group_a046_discretewm`，也可以直接用已验证的 bat 启动。

IDE 请选择已安装基础依赖的独立解释器。

## 7. 常见问题

- 网页提示接口不可用：先检查 healthz 和后端终端。
- 模型不可用：正式Stage2已交付。缺少权重配置或神经依赖时，按[最终复现指南](FINAL_REPRODUCTION.md)设置；传统基线独立运行。
- 容量不足：改用更长、清晰的语音或 8 位载荷。
- PESQ 未安装：不影响基础演示；当前 Windows Python 3.13 无匹配 wheel。
- 重新安装依赖时使用 requirements-windows-lock.txt 复现本机版本；前端运行 `corepack pnpm@10.12.4 install --frozen-lockfile`，不运行 npm install。

## 静态服务补充

`start_backend.bat` 现走 `deploy.stage4.serve`，新增 `/readyz`，默认允许本地 Vite origin。新克隆可以使用仓库内 `.venv`，既有独立环境继续通过原默认位置或 `A046_PYTHON` 选择。科研同步和学习型对照入口见根 README。
