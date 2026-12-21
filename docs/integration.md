# 统一前端、HTTP 接口与部署

> **历史记录（第一、二阶段）**：下文数据、环境和未完成事项均对应当时的实验版本。最终状态、正式权重和现行运行方式见 [根 README](../README.md)、[最终复现指南](FINAL_REPRODUCTION.md) 和[最终评估](research/stage7/STAGE7_FORMAL_EVALUATION_REPORT.md)。历史 A/B 标识分别指唐丹霖、吴涵语。

课程上游的接入规范要求同步的 `multipart/form-data` HTTP POST，上传素材、方法 ID 和 JSON 格式参数，收到 1 至 20 个可访问的结果文件条目。本组代码保留上游页面与处理组件，通过一份方法 JSON、目录索引和样例完成登记。

## 本地接口

| 请求 | 用途 |
| --- | --- |
| `GET /healthz` | 验证服务已启动 |
| `POST /api/process` | 上传 `input_file` 及 `method_id=group_a046_discretewm` 和可解析的 `parameters` |
| `GET /api/results/<token>/<filename>` | 下载单次任务结果。WAV 支持范围请求 |

Windows 若没有 curl，可使用前端页面。Ubuntu 或有 curl 的终端可在 Fork 根目录执行以下例子。

```bash
curl -f http://127.0.0.1:8000/healthz
curl -f http://127.0.0.1:8000/api/process \
  -F method_id=group_a046_discretewm \
  -F 'parameters={"operation":"embed_extract","watermark":"10100101","strength":0.28}' \
  -F 'input_file=@public/samples/group_a046_discretewm/input.wav;type=audio/wav'
```

返回体的 `artifacts[].url` 是以接口服务为基准的相对地址。下载 WAV 后用提取模式再次提交即可从文件本身独立验证。

服务默认只监听 `127.0.0.1:8000`，支持 Vite 常用的本地前端来源 `http://127.0.0.1:5173` 和预览来源 `http://127.0.0.1:4173`，也接受对应 localhost 地址。如果 Vite 因端口占用换了端口，可以通过环境变量 `A046_ALLOWED_ORIGINS` 添加浏览器地址的完整来源。

每次任务使用独立临时目录。读取结果后清理临时输入和输出。结果只在服务内存中暂存 20 分钟，容量上限 48 MiB，超限优先淘汰最早任务，服务重启后也会清空。按两个并行任务运行，超出并发返回 503。令牌结果链接可在保留期内下载，实际公开部署应避免分享含个人录音的链接。

## 华为云联调需要完成的内容

最终提交前，在选定 CPU 实例上使用 Python 依赖文件创建环境。Waitress 可通过 `python service.py --host 127.0.0.1 --port 8000` 启动。在 HTTPS 反向代理上转发 `/api/process`、`/api/results/` 和 `/healthz`。同一服务进程提供处理与结果下载，两者使用同一结果缓存。为公网访问配置与课程使用场景匹配的请求体大小和速率限制。

将方法配置中的 `adapter.endpoint` 改成真实可访问的 HTTPS 接口。前端和接口若是不同域，设置 `A046_ALLOWED_ORIGINS` 为真实前端来源，例如 `https://frontend.example`，然后重启服务。部署后从校园外网络或手机热点验证网页上传、预览、下载和重新提取。服务地址确认可用后再将 Fork 分支和 README 链接填写到课程 PR。

[课程接入规范](https://github.com/lym-lab/algorithm_research_frontend/blob/main/docs/算法接入规范.md) · [课程提交指南](https://github.com/lym-lab/algorithm_research_frontend/blob/main/docs/算法提交指南.md)

## 已完成的本地验收

课程前端的验证基于上游 `main` 的提交 `bc0f3995608f42b1b225e087f8062287e32376b7`。构建和测试使用核对过 Git blob 哈希的上游快照，未使用本组远端分支。

- `npm test` 通过 6 项课程前端测试，`npm run build` 通过。
- 将本组方法配置交给上游配置校验函数，验证通过，样例相对路径存在。
- Python `unittest` 通过 6 项测试，覆盖 8/32 位往返、失败时保留原输出、静音、HTTP 文件与报告、范围请求、错误提示和跨域。
- Chromium 联调通过，覆盖方法集合、加载样例、真实 multipart 上传、WAV 播放元数据、WAV 与 JSON 下载、再次上传下载的文件并提取。测试保持步长 0.28，提取结果为 `10100101`。

[浏览器运行截图](browser-demo.png)

## 第二阶段接口变更

Flask 路由和课程产物结构延续第一阶段。`parameters` 可选传入 `backend`、`seed`、`position_mode`。请求中的 `checkpoint_path` 会得到 400，服务端选择 Lite 模型时从 `A046_CHECKPOINT_PATH` 读取权重路径。模型、依赖或权重缺失时返回 503。Python 接口语义、实际落盘校验和联调状态见 [第二阶段接口](stage2/interface.md)。
