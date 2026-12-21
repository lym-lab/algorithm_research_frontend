FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    HF_ENDPOINT=https://hf-mirror.com

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg libsndfile1 git curl && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -i https://pypi.tuna.tsinghua.edu.cn/simple -r /app/requirements.txt

COPY src /app/src
COPY scripts /app/scripts
COPY service /app/service
COPY frontend /app/frontend
COPY assets /app/assets
COPY submission /app/submission
COPY repos/bsrnn /app/repos/bsrnn

# 权重通过挂载卷或构建前放入 /app/checkpoints（避免镜像过大）
# 必需目录：checkpoints/bsrnn-vocals, checkpoints/spk_resnetse
EXPOSE 8000 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s \
  CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "service.app:app", "--host", "0.0.0.0", "--port", "8000"]
