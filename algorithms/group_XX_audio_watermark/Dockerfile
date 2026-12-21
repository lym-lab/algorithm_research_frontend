FROM python:3.11-slim

WORKDIR /app

# Install FFmpeg for real-world MP3/Opus codec attack evaluation
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -i https://pypi.tuna.tsinghua.edu.cn/simple -r /app/requirements.txt

COPY . /app

EXPOSE 8000

ENV PORT=8000
CMD ["python3", "server.py"]
