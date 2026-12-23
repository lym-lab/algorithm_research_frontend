"""Start the existing trained MaskMark API and serve the course site on one loopback port."""
import argparse
import json
import os
from pathlib import Path
import socket
import sys
import threading
import time
from urllib.request import urlopen
import webbrowser

HERE = Path(__file__).resolve().parents[1]
METHOD = 'group_a073_maskmark'
ALGO = HERE / 'algorithms' / METHOD
BASE = 'http://127.0.0.1:8000'
STUDIO = '/samples/' + METHOD + '/studio/index.html'
WEIGHTS = 'maskmark_a073_step20k.pt'
DEFAULT = HERE / 'models' / WEIGHTS
if not DEFAULT.is_file() and (HERE.parent / 'p100_v2_result' / WEIGHTS).is_file():
    DEFAULT = HERE.parent / 'p100_v2_result' / WEIGHTS


def ready():
    try:
        with urlopen(BASE + '/health', timeout=2) as response:
            status = json.load(response)
        with urlopen(BASE + '/studio/transforms', timeout=2) as response:
            spec = json.load(response)
        if (len(spec.get('names', [])), spec.get('count'), spec.get('probability')) != (8, 3, .25):
            return False
        if len(spec.get('conditions', [])) != 18 or 'mp3' not in spec['conditions']:
            return False
        with urlopen(BASE + STUDIO, timeout=2) as response:
            page = response.read(4096)
        return status.get('method_id') == METHOD and status.get('checkpoint_loaded') and b'MaskMark' in page
    except (OSError, ValueError, AttributeError):
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--no-browser', action='store_true')
    parser.add_argument('--checkpoint', type=Path, default=Path(os.environ.get('MASKMARK_CHECKPOINT') or DEFAULT))
    args = parser.parse_args()
    link = BASE + STUDIO + '#embed'
    print('MaskMark · 本地语音水印演示', flush=True)
    print(link, flush=True)
    with socket.socket() as client:
        client.settimeout(1)
        used = client.connect_ex(('127.0.0.1',8000)) == 0
    if used:
        if ready():
            if not args.no_browser:
                webbrowser.open(link)
            print('已有演示服务正在运行。')
            return
        raise SystemExit('本机 8000 端口已被占用。请先关闭占用该端口的旧服务，再重新启动演示。')
    ckpt = args.checkpoint.resolve()
    if not ckpt.is_file():
        raise SystemExit('未找到训练权重。请核对路径或设置 MASKMARK_CHECKPOINT。\n' + str(ckpt))
    os.environ['MASKMARK_CHECKPOINT'] = str(ckpt)
    os.environ.setdefault('MASKMARK_DEVICE','cpu')
    os.environ.setdefault('MASKMARK_WORK_DIR',str(HERE / 'test_results' / 'maskmark' / 'jobs'))
    os.environ.setdefault('MPLCONFIGDIR',str(HERE / 'test_results' / 'maskmark' / 'mpl'))
    os.environ.setdefault('OMP_NUM_THREADS','4')
    os.environ.setdefault('MKL_NUM_THREADS','4')
    print('正在加载 ' + ckpt.name + '，首次启动可能需要几秒钟。', flush=True)
    sys.path.insert(0, str(ALGO))
    import uvicorn
    from fastapi.staticfiles import StaticFiles
    from fastapi.responses import RedirectResponse
    from server.app import app, engine, lock, LIMIT
    from studio_transforms import install_transforms
    if not engine.checkpoint_loaded:
        raise SystemExit('训练权重未加载，已停止演示服务。')
    install_transforms(app, engine, lock, LIMIT)
    # Keep the course service contract unchanged. Serve only public assets, never the project root.
    app.mount('/samples/' + METHOD,StaticFiles(directory=HERE/'public'/'samples'/METHOD,html=True))
    dist = HERE / 'dist'
    if (dist/'index.html').is_file():
        app.mount('/',StaticFiles(directory=dist,html=True))
    else:
        @app.get('/')
        def index():
            return RedirectResponse(STUDIO)
        print('课程平台尚未构建。分步演示可用，平台首页需在仓库下运行 npm run build。')
    def open_when_ready():
        for _ in range(80):
            if ready():
                webbrowser.open(link)
                return
            time.sleep(.25)
    if not args.no_browser:
        threading.Thread(target=open_when_ready,daemon=True).start()
    print('演示期间请保留本窗口。按 Ctrl+C 停止服务。',flush=True)
    uvicorn.run(app,host='127.0.0.1',port=8000,access_log=False)


if __name__ == '__main__':
    main()
