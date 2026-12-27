# 语音保护复现服务镜像（a001 / a009 / a090）
# 权重与上游代码都不进镜像：运行时用挂载卷 /app/checkpoints 与 /app/third_party 提供。
FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    TZ=Asia/Shanghai \
    HF_HOME=/app/checkpoints/hf

# Ubuntu 22.04 自带 Python 3.10，直接用
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip \
        ffmpeg libsndfile1 libgomp1 \
        git curl ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3 /usr/local/bin/python

WORKDIR /app
COPY requirements/ requirements/

# 1) 先把 setuptools 钉到还带 pkg_resources 的版本（openai-whisper 的 setup.py 依赖它）
# 2) torch 走 PyTorch 官方 cu121 索引
# 3) 其余依赖用 --no-build-isolation：openai-whisper 是 sdist，隔离构建会装最新 setuptools 而失败
RUN python -m pip install --upgrade pip \
    && python -m pip install "setuptools==75.6.0" wheel \
    && python -m pip install -r requirements/torch_cu121.txt \
         --index-url https://download.pytorch.org/whl/cu121 \
    && python -m pip install --no-build-isolation -r requirements/core.txt

COPY . .

# 上游三个仓库 + 权重都在挂载卷里（见 docker-compose.yml），所以只在启动时检查
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=10s --start-period=300s --retries=6 \
    CMD curl -fsS http://127.0.0.1:8000/health || exit 1

CMD ["sh", "-c", "test -d third_party/E2E-VGuard || (echo '缺少 third_party/E2E-VGuard：先在宿主机跑 python tasks.py upstream' && exit 1); exec python -m uvicorn app.backend.main:app --host 0.0.0.0 --port 8000"]
