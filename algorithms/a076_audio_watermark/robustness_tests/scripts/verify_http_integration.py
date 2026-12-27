"""Verify the existing service over loopback HTTP using the supplied speech input."""
import argparse
import hashlib
from http.server import ThreadingHTTPServer
import importlib
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--algorithm-dir', type=Path, default=ROOT.parent)
    args = parser.parse_args()
    sys.path.insert(0, str(args.algorithm_dir.resolve()))
    service = importlib.import_module('server')
    from watermark import read_wav, write_wav
    scratch = Path('work/http_verification').resolve()
    scratch.mkdir(parents=True, exist_ok=True)
    summary = {'scope': 'Local loopback only; no cloud availability claim', 'tests': []}
    with tempfile.TemporaryDirectory(dir=scratch) as temporary:
        temp = Path(temporary).resolve()
        if not temp.is_relative_to(scratch):
            raise ValueError('Temporary directory outside task scratch')
        service.RESULTS = temp / 'service_results'
        service.RESULTS.mkdir()
        http = ThreadingHTTPServer(('127.0.0.1', 0), service.Handler)
        service.PUBLIC_BASE = f'http://127.0.0.1:{http.server_port}'
        thread = threading.Thread(target=http.serve_forever, daemon=True)
        thread.start()

        def request(parameters, files):
            boundary = 'A076RealInputIntegrationBoundary'
            body = bytearray()
            fields = {'method_id': service.METHOD_ID, 'parameters': json.dumps(parameters)}
            for name, value in fields.items():
                body.extend(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode())
            for name, file in files.items():
                body.extend(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"; filename="{file.name}"\r\nContent-Type: application/octet-stream\r\n\r\n'.encode())
                body.extend(file.read_bytes())
                body.extend(b'\r\n')
            body.extend(f'--{boundary}--\r\n'.encode())
            with urlopen(Request(service.PUBLIC_BASE + '/process', data=body,
                                 headers={'Content-Type': 'multipart/form-data; boundary=' + boundary}), timeout=300) as response:
                if response.headers.get('Access-Control-Allow-Origin') != '*':
                    raise AssertionError('Missing CORS header')
                return json.load(response)

        try:
            with urlopen(service.PUBLIC_BASE + '/health', timeout=10) as response:
                assert json.load(response)['status'] == 'ok'
            summary['tests'].append({'case': 'health', 'passed': True})
            reference = ROOT / 'audio_real/a01_speech.wav'
            truth = ''.join((ROOT / 'audio_real/smoke_watermark.txt').read_text().split())
            started = time.perf_counter()
            embedded = request({'operation': 'embed', 'watermark_bits': truth}, {'original': reference})
            downloaded = {}
            for item in embedded['artifacts']:
                data = urlopen(item['url'], timeout=30).read()
                filename = item['url'].split('/')[-1]
                downloaded[filename] = data
                (temp / filename).write_bytes(data)
            assert downloaded['marked.wav'] == (ROOT / 'audio_real/a01_speech_marked.wav').read_bytes()
            assert ''.join(downloaded['key.txt'].decode().split()) == ''.join((ROOT / 'audio_real/a01_speech_key.txt').read_text().split())
            summary['tests'].append({'case': 'http_embed_download_matches_local', 'passed': True,
                                     'seconds': time.perf_counter() - started,
                                     'marked_sha256': hashlib.sha256(downloaded['marked.wav']).hexdigest()})
            clip = temp / 'middle.wav'
            write_wav(clip, read_wav(temp / 'marked.wav')[441000:882000])
            key = ''.join(downloaded['key.txt'].decode().split())
            started = time.perf_counter()
            # No original watermark is sent to the Extract request.
            extracted = request({'operation': 'extract', 'key_bits': key}, {'original': reference, 'attacked': clip})
            files = {item['url'].split('/')[-1]: urlopen(item['url'], timeout=30).read() for item in extracted['artifacts']}
            recovered = ''.join(files['recovered.txt'].decode().split())
            errors = sum(a != b for a, b in zip(recovered, truth))
            assert len(recovered) == 4096 and errors == 0
            summary['tests'].append({'case': 'http_extract_T04_without_truth_input', 'passed': True,
                                     'restored_bits': len(recovered), 'error_bits': errors, 'ber': errors / 4096,
                                     'seconds': time.perf_counter() - started})
        finally:
            http.shutdown()
            http.server_close()
            thread.join(timeout=10)
    (ROOT / 'http_verification.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
