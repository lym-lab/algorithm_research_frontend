"""FastAPI service for the N047 MP3 demonstration."""

from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import anyio
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.staticfiles import StaticFiles
from mutagen import MutagenError

from .course import ArtifactStore, router as course_router
from .mp3 import MP3Error, huffman_tables
from .watermark import configured_key, detect, protect


ROOT = Path(__file__).resolve().parent.parent
COURSE_DIST = Path(os.environ.get('N047_COURSE_DIST', ROOT / 'course-frontend' / 'dist')).resolve()
MAX_BYTES = 12 * 1024 * 1024
MEDIA_TYPES = {'audio/mpeg', 'audio/mp3', 'application/octet-stream'}


def create_app(key=None):
    @asynccontextmanager
    async def lifespan(app):
        app.state.key = key if key is not None else configured_key()
        huffman_tables()
        app.state.processing = anyio.CapacityLimiter(2)
        app.state.run_algorithm = run_algorithm
        with TemporaryDirectory(prefix='n047-artifacts-') as directory:
            app.state.artifacts = ArtifactStore(directory)
            yield

    app = FastAPI(title='N047 MP3 水印实验', lifespan=lifespan)

    async def read_upload(request):
        media = request.headers.get('content-type', '').split(';', 1)[0].lower()
        if media not in MEDIA_TYPES:
            raise HTTPException(415, '请以 audio/mpeg 或 application/octet-stream 上传 MP3 文件')
        size = request.headers.get('content-length')
        if size is not None and (not size.isdecimal() or len(size) > 10 or int(size) > MAX_BYTES):
            raise HTTPException(413, '上传上限为 12 MiB')
        data = bytearray()
        async for block in request.stream():
            if len(data) + len(block) > MAX_BYTES:
                raise HTTPException(413, '上传上限为 12 MiB')
            data.extend(block)
        if not data:
            raise HTTPException(422, '请上传非空 MP3 文件')
        return bytes(data)

    async def run_algorithm(request, algorithm, data):
        try:
            return await anyio.to_thread.run_sync(
                algorithm, data, request.app.state.key, limiter=request.app.state.processing,
            )
        except (MP3Error, MutagenError) as error:
            raise HTTPException(422, str(error)) from error

    @app.get('/healthz')
    def health():
        return {'status': 'ok', 'method': 'n047-frame-watermark-v1'}

    @app.post('/api/protect', responses={200: {'content': {'audio/mpeg': {}}}})
    async def protect_mp3(request: Request):
        audio, stats = await run_algorithm(request, protect, await read_upload(request))
        return Response(audio, media_type='audio/mpeg', headers={
            'Content-Disposition': 'attachment; filename="n047-protected.mp3"',
            'X-N047-Frames': str(stats['frames']),
            'X-N047-Watermarked-Frames': str(stats['watermarked_frames']),
            'X-N047-Changed-Sign-Bits': str(stats['changed_sign_bits']),
        })

    @app.post('/api/detect')
    async def detect_mp3(request: Request):
        return await run_algorithm(request, detect, await read_upload(request))

    app.include_router(course_router)
    if (COURSE_DIST / 'index.html').is_file():
        @app.get('/methods/n047_mp3.json', include_in_schema=False)
        def course_manifest(request: Request):
            manifest = json.loads((COURSE_DIST / 'methods/n047_mp3.json').read_text(encoding='utf-8'))
            manifest['adapter']['endpoint'] = str(request.url_for('process_n047'))
            return manifest

    app.mount('/standalone', StaticFiles(directory=ROOT / 'web', html=True), name='standalone')
    app.mount('/results', StaticFiles(directory=ROOT / 'results'), name='results')
    frontend = COURSE_DIST if (COURSE_DIST / 'index.html').is_file() else ROOT / 'web'
    app.mount('/', StaticFiles(directory=frontend, html=True), name='web')
    return app


app = create_app()
