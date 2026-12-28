"""Local classroom launcher; --check never opens a browser or binds a port."""
import sys, webbrowser
from werkzeug.serving import make_server
from lab import app, samples, ROOT, env_python
from check_a018 import ready_44k


def check():
    if not ready_44k(): raise SystemExit('Check SilentCipher 44.1k files in README.md')
    for env in ('mimicblocker','safespeech'):
        if not env_python(env).is_file(): raise SystemExit('Missing environment: '+env)
    if 'single' not in samples(): raise SystemExit('Missing SafeSpeech sample or feature')
    for name in ('results/lesson02/resample_16k.wav','results/A002/upstream_cpu_26.json','projects/SafeSpeech/checkpoints/base_models/G_0.pth','projects/Mimic-Blocker/model/checkpoints/generator_hubert.pth','projects/Mimic-Blocker/model/checkpoints/generator_wavlm.pth'):
        if not (ROOT/name).is_file(): raise SystemExit('Missing: '+name)
    with app.test_client() as client:
        for url in ('/','/sample','/voice','/libritts'):
            with client.get(url) as r:
                if r.status_code!=200: raise SystemExit('Check failed: '+url)
    print('Ready: local pages and sample files. No inference performed.',flush=True)

if __name__=='__main__':
    check()
    if '--check' not in sys.argv:
        with make_server('127.0.0.1',7860,app,threaded=True) as server:
            url='http://127.0.0.1:7860/'
            print(url,'  Ctrl+C to stop',flush=True)
            webbrowser.open(url)
            server.serve_forever()
