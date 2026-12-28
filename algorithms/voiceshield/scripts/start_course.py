"""Serve the local course build and model API on loopback only."""
import json, sys, webbrowser
from contextlib import ExitStack
from threading import Thread
from urllib.request import build_opener, ProxyHandler
from flask import Flask
from werkzeug.serving import make_server
from start_lab import app, ROOT, check

build=ROOT.parents[1]/'dist'
site=Flask('course',static_folder=str(build),static_url_path='')
@site.get('/')
def index(): return site.send_static_file('index.html')

if __name__=='__main__':
    check()
    with site.test_client() as c:
        for url in ('/','/methods/index.json'):
            with c.get(url) as r:
                if r.status_code!=200: raise SystemExit('Course build missing: run npm run build first.')
        methods=json.loads((build/'methods/index.json').read_bytes())
        from lab import samples
        choices=samples()
        if 'long' not in choices: raise SystemExit('Prepare the long SafeSpeech feature: repository README')
        def current(rel):
            src=build.parent/'public'/rel
            target=build/rel
            if not src.is_file() or not target.is_file() or src.read_bytes()!=target.read_bytes():
                raise SystemExit(f'Missing or stale {rel}; check public and run npm run build.')
        current('methods/index.json')
        for name in ('local_silentcipher','local_mimic_blocker','local_safespeech'):
            if methods.count(name+'.json')!=1: raise SystemExit('Check index: '+name)
            current('methods/'+name+'.json')
            meta=json.loads((build/'methods'/(name+'.json')).read_bytes())
            if meta['id']!=name or meta['adapter']['endpoint']!='http://127.0.0.1:7860/course/process':
                raise SystemExit('Check local method ID and endpoint: '+name)
            for ex in meta['examples']:
                for field in ('input','output'):
                    current(ex[field]['src'])
            if name=='local_safespeech':
                inputs={(build/ex['input']['src']).read_bytes() for ex in meta['examples']}
                keys={'single','long'}
                if not keys<=choices.keys() or not {choices[k]['path'].read_bytes() for k in keys}<=inputs<={item['path'].read_bytes() for item in choices.values()}:
                    raise SystemExit('SafeSpeech examples do not match prepared WAV files.')
    print('Course build: 3 methods and examples ready.',flush=True)
    if '--check' in sys.argv: sys.exit(0)
    with ExitStack() as stack:
        for application,port in ((app,7860),(site,4173)):
            server=stack.enter_context(make_server('127.0.0.1',port,application,threaded=True))
            thread=Thread(target=server.serve_forever,daemon=True)
            thread.start();stack.callback(thread.join);stack.callback(server.shutdown)
        url='http://127.0.0.1:4173/'
        print(url,'Ctrl+C to stop both services.',flush=True)
        if '--smoke' in sys.argv:
            opener=build_opener(ProxyHandler({}))
            for u in (url,url+'methods/index.json','http://127.0.0.1:7860/voice'):
                with opener.open(u,timeout=10) as r: assert r.status==200 and r.read()
        else:
            if '--headless' not in sys.argv: webbrowser.open(url)
            try: thread.join()
            except KeyboardInterrupt: pass
