FROM python:3.12-slim
WORKDIR /opt/a046
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/* \
    && useradd --system --create-home --uid 10001 a046
COPY deploy/requirements-cpu.txt /opt/a046/requirements-cpu.txt
RUN python -m pip install --no-cache-dir -r requirements-cpu.txt
COPY watermark /opt/a046/watermark
COPY experiments /opt/a046/experiments
COPY quality.py service.py /opt/a046/
COPY deploy/start.sh /opt/a046/deploy/start.sh
USER a046
ENV A046_HOST=0.0.0.0 A046_PORT=8000
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=4s --retries=3 CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=3).close()"]
ENTRYPOINT ["/bin/sh", "/opt/a046/deploy/start.sh"]
