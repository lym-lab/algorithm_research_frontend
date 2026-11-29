"""Run with the local Anaconda Python. Enter the AutoDL password at startup."""
import getpass
import io
import json
import os
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import paramiko
import soundfile as sf
from flask import Flask, abort, jsonify, request, send_from_directory

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 51 * 1024 * 1024
origin = "http://127.0.0.1:5173"
model_dir = "/root/autodl-tmp/alignmark-repro/upstream/AlignMark"


@app.before_request
def local_only():
    if request.host != "127.0.0.1:8765" or request.headers.get("Origin") not in (None, origin):
        abort(403)


@app.after_request
def cors(response):
    response.headers["Access-Control-Allow-Origin"] = origin
    return response


@app.post("/alignmark/embed")
def embed():
    upload = request.files.get("input_file")
    try:
        payload = json.loads(request.form.get("parameters", "{}"))["payload"]
        if not isinstance(payload, str) or not re.fullmatch("[01]{16}", payload):
            raise ValueError
    except (ValueError, KeyError, TypeError):
        return jsonify(error="请输入 16 个二进制数字。"), 400
    if not upload:
        return jsonify(error="请选择音频。"), 400
    try:
        with sf.SoundFile(upload.stream) as audio:
            if not 0 < audio.frames / audio.samplerate <= 60 or audio.channels > 8:
                return jsonify(error="请选择 60 秒以内、最多 8 声道的音频。"), 400
            waveform = audio.read(dtype="float32", always_2d=True).mean(axis=1)
            wav = io.BytesIO()
            sf.write(wav, waveform, audio.samplerate, format="WAV")
            wav.seek(0)
    except (RuntimeError, ValueError):
        return jsonify(error="无法读取音频，请选择 WAV 或 FLAC 文件。"), 400
    job = uuid4().hex
    source = f"/tmp/alignmark_{job}.wav"
    target = f"/tmp/alignmark_{job}_marked.wav"
    output = Path(results.name) / f"{job}.wav"
    try:
        with paramiko.SSHClient() as ssh:
            ssh.load_host_keys(str(Path.home() / ".ssh" / "known_hosts"))
            ssh.connect(os.environ["ALIGNMARK_SSH_HOST"], port=int(os.environ.get("ALIGNMARK_SSH_PORT", "22")), username=os.environ["ALIGNMARK_SSH_USER"],
                        password=password, timeout=15, allow_agent=False, look_for_keys=False)
            with ssh.open_sftp() as sftp:
                try:
                    sftp.putfo(wav, source)
                    command = (f"cd {model_dir} && OMP_NUM_THREADS=4 /root/alignmark-env/bin/python "
                               f"main.py embed --device cpu --input {source} --output {target} --message {payload}")
                    _, log, _ = ssh.exec_command(command, timeout=300)
                    log.channel.set_combine_stderr(True)
                    diagnostic = log.read()
                    if log.channel.recv_exit_status():
                        raise RuntimeError(diagnostic[-1500:].decode(errors="replace"))
                    sftp.get(target, str(output))
                finally:
                    for filename in (source, target):
                        try:
                            sftp.remove(filename)
                        except FileNotFoundError:
                            pass
    except Exception:
        app.logger.exception("AutoDL inference failed")
        return jsonify(error="AutoDL 推理失败，请检查服务器连接和后端日志。"), 502
    return jsonify(message="已生成含 16 位水印的音频。", artifacts=[dict(
        kind="audio", label="水印音频", filename="alignmark.wav", url=f"/results/{job}.wav")])


@app.get("/results/<filename>")
def result(filename):
    return send_from_directory(results.name, filename, mimetype="audio/wav")


if __name__ == "__main__":
    password = getpass.getpass("AutoDL SSH password: ") if sys.stdin.isatty() else sys.stdin.readline().strip()
    with TemporaryDirectory(prefix="alignmark_results_") as directory:
        from types import SimpleNamespace
        results = SimpleNamespace(name=directory)
        app.run(host="127.0.0.1", port=8765, threaded=False)
