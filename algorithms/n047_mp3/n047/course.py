"""HTTP multipart adapter for the course's algorithm research frontend."""

from collections import deque
import json
import secrets
from pathlib import Path
from time import monotonic

from fastapi import APIRouter, HTTPException, Request
from starlette.datastructures import UploadFile
from starlette.responses import FileResponse, JSONResponse

from .watermark import detect, protect
from .course_experiment import experiment, experiment_message


METHOD_ID = 'n047_mp3'
ARTIFACT_TTL_S = 600
ARTIFACT_LIMIT = 96 * 1024 * 1024
MAX_AUDIO_BYTES = 12 * 1024 * 1024
MULTIPART_LIMIT = MAX_AUDIO_BYTES + 64 * 1024
MEDIA_TYPES = {'audio/mpeg', 'audio/mp3', 'audio/x-mp3', 'application/octet-stream'}
FILES = {'protected.mp3': ('audio', 'audio/mpeg'), 'report.json': ('json', 'application/json')}
LABELS = {'intact': '登记后的音频完整', 'changed': '登记后的音频已变化', 'unverified': '无法验证此音频'}
router = APIRouter()


class ArtifactStore:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.entries = {}
        self.order = deque()
        self.used = 0

    def prune(self, incoming=0):
        cutoff = monotonic() - ARTIFACT_TTL_S
        while self.order:
            token = self.order[0]
            created, size, names = self.entries[token]
            if created >= cutoff and self.used + incoming <= ARTIFACT_LIMIT:
                break
            for name in names:
                (self.directory / token / name).unlink(missing_ok=True)
            (self.directory / token).rmdir()
            self.order.popleft()
            del self.entries[token]
            self.used -= size

    def save(self, files):
        size = sum(len(data) for data in files.values())
        self.prune(size)
        token = secrets.token_urlsafe(24)
        path = self.directory / token
        path.mkdir(mode=0o700)
        try:
            for name, data in files.items():
                (path / name).write_bytes(data)
        except OSError:
            for name in files:
                (path / name).unlink(missing_ok=True)
            path.rmdir()
            raise
        self.entries[token] = (monotonic(), size, tuple(files))
        self.order.append(token)
        self.used += size
        return token

    def get(self, token, filename):
        self.prune()
        entry = self.entries.get(token)
        if entry is None or filename not in entry[2]:
            raise HTTPException(404, '结果已过期或不存在，请重新处理')
        return self.directory / token / filename


async def read_course_upload(request):
    if request.headers.get('content-type', '').split(';', 1)[0].strip().lower() != 'multipart/form-data':
        raise HTTPException(415, '此接口接受 multipart/form-data')
    size = request.headers.get('content-length')
    if size is not None and (not size.isdecimal() or len(size) > 10 or int(size) > MULTIPART_LIMIT):
        raise HTTPException(413, '上传上限为 12 MiB')

    received = 0

    async def bounded_receive():
        nonlocal received
        message = await request.receive()
        received += len(message.get('body', b''))
        if received > MULTIPART_LIMIT:
            raise HTTPException(413, '上传上限为 12 MiB')
        return message

    form_request = Request(request.scope, receive=bounded_receive)
    async with form_request.form(max_files=1, max_fields=2, max_part_size=1024) as form:
        if form.get('method_id') != METHOD_ID:
            raise HTTPException(422, 'method_id 与当前方法不匹配')
        try:
            params = json.loads(form.get('parameters', '{}'))
        except (ValueError, TypeError) as error:
            raise HTTPException(422, 'parameters 需要有效的 JSON 对象') from error
        if not isinstance(params, dict) or set(params) - {'operation', 'experiment_id'}:
            raise HTTPException(422, '请选择保护或检测操作')
        if params.get('operation') not in ('protect', 'detect', 'paper_protect', 'sync_protect', 'experiment_detect'):
            raise HTTPException(422, '请选择有效的保护或检测操作')
        if not isinstance(params.get('experiment_id', ''), str):
            raise HTTPException(422, '实验编号应为文本')
        audio = form.get('audio')
        if not isinstance(audio, UploadFile) or not audio.size:
            raise HTTPException(422, '请上传非空 MP3')
        if audio.size > MAX_AUDIO_BYTES:
            raise HTTPException(413, '上传上限为 12 MiB')
        if audio.content_type not in MEDIA_TYPES:
            raise HTTPException(415, '请上传 MP3 文件')
        return params['operation'], params.get('experiment_id', '').strip(), await audio.read()


def detection_message(result):
    text = LABELS[result['status']]
    if result['status'] == 'unverified':
        return text + '。请使用本服务登记的文件，或检查文件是否在转码后丢失登记。'
    if result['watermark_ber'] is not None:
        text += f"。水印 BER {result['watermark_ber']:.2%}"
    if result['intervals']:
        ranges = '、'.join(f"{part['start_s']:.3f}–{part['end_s']:.3f} 秒" for part in result['intervals'][:3])
        text += f'。疑似区间 {ranges}'
        if len(result['intervals']) > 3:
            text += '，完整区间见报告'
    return text + '。'


@router.post('/api/course/n047', name='process_n047')
async def process_n047(request: Request):
    try:
        operation, experiment_id, data = await read_course_upload(request)
        run = request.app.state.run_algorithm
        if operation == 'protect':
            audio, report = await run(request, protect, data)
            if len(audio) > MAX_AUDIO_BYTES:
                raise HTTPException(413, '保护后的文件超过 12 MiB，请缩短输入音频')
            message = f"已保护 {report['watermarked_frames']} / {report['frames']} 帧，可试听并下载。"
            files = {'protected.mp3': audio}
        elif operation == 'detect':
            report = await run(request, detect, data)
            message = detection_message(report)
            files = {}
        else:
            key = None
            if operation == 'experiment_detect':
                if not experiment_id:
                    raise HTTPException(422, '请填写论文实验或同步增强保护时返回的实验编号')
                record = request.app.state.artifacts.get(experiment_id, 'calibration.key')
                key = json.loads(record.read_bytes())
            audio, report, calibration = await run(request, experiment, (operation, data, key))
            files = {}
            if calibration is None:
                message = experiment_message(report)
            else:
                experiment_id = request.app.state.artifacts.save({
                    'calibration.key': json.dumps(calibration, separators=(',', ':')).encode()
                })
                report['experiment_id'] = experiment_id
                files['protected.mp3'] = audio
                message = (f"已嵌入 {report['payload_bits']} 位特征。请下载音频，再上传并选择「实验回验」。"
                           f"实验编号 {experiment_id} 约 10 分钟内有效。")
        files['report.json'] = json.dumps(report, indent=2, ensure_ascii=False).encode()
        token = request.app.state.artifacts.save(files)
        results = [
            {
                'kind': FILES[name][0],
                'label': '带水印 MP3' if name == 'protected.mp3' else '本次处理报告',
                'filename': name,
                'url': request.url_for('course_artifact', token=token, filename=name).path,
            }
            for name in files
        ]
        if 'experiment_id' in report:
            results[0]['experiment_id'] = report['experiment_id']
        return {'message': message, 'artifacts': results}
    except HTTPException as error:
        return JSONResponse({'error': str(error.detail)}, status_code=error.status_code)


@router.get('/api/course/artifacts/{token}/{filename}', name='course_artifact')
async def course_artifact(request: Request, token: str, filename: str):
    if filename not in FILES:
        raise HTTPException(404, '结果不存在')
    path = request.app.state.artifacts.get(token, filename)
    return FileResponse(path, media_type=FILES[filename][1], headers={
        'Cache-Control': 'private, no-store',
        'X-Content-Type-Options': 'nosniff',
    })
