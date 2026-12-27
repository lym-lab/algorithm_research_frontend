"""A076 experiment harness. Python 3.10+, ffmpeg and ffprobe; no algorithm included."""
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import shutil
import sys
import time
import wave
from datetime import datetime, timezone

FIELDS = ['run_id', 'date_utc', 'sample', 'condition', 'crop', 'status',
          'true_start_sample', 'true_end_sample', 'located_start_sample',
          'location_error_samples', 'location_success', 'correlation_peak',
          'matched_segments', 'direct_bits', 'recovered_bits', 'error_bits',
          'ber', 'extract_seconds', 'error', 'evidence']


def read_bits(path):
    text = Path(path).read_text(encoding='utf-8-sig')
    bits = ''.join(text.split())
    if len(bits) != 4096 or set(bits) - {'0', '1'}:
        raise ValueError('Watermark must contain exactly 4096 binary digits (whitespace allowed)')
    return bits


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def run_command(args, log, timeout):
    p = subprocess.run([str(a) for a in args], capture_output=True,
                       text=True, encoding='utf-8', errors='replace', timeout=timeout)
    log.append({'argv': [str(a) for a in args], 'returncode': p.returncode,
                'stdout': p.stdout, 'stderr': p.stderr})
    if p.returncode:
        raise RuntimeError(f'Command failed: {args[0]}: {p.stderr[-1200:]}')
    return p.stdout


def wav_info(path):
    with wave.open(str(path), 'rb') as w:
        info = (w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes())
        if len(w.readframes(info[3])) != info[0] * info[1] * info[3]:
            raise ValueError(f'{path}: truncated WAV payload')
    if info[:3] != (1, 2, 44100):
        raise ValueError(f'{path}: expected PCM WAV 44.1 kHz mono 16-bit, got {info[:3]}')
    return info[3]


def crop_wav(source, dest, start, end):
    with wave.open(str(source), 'rb') as src:
        if not 0 <= start < end <= src.getnframes():
            raise ValueError('Crop outside decoded audio; refusing silent truncation')
        src.setpos(start)
        data = src.readframes(end - start)
        with wave.open(str(dest), 'wb') as out:
            out.setparams(src.getparams())
            out.writeframes(data)


def assess(result, truth, tolerance):
    # Ground truth is used only here, never passed into Extract.
    if not isinstance(result, dict):
        raise ValueError('Adapter result must be a dict')
    located = result.get('located_start_sample')
    if located is not None and (type(located) is not int or located < 0):
        raise ValueError('located_start_sample must be a nonnegative integer or null')
    error = None if located is None else located - truth
    bits = result.get('bits')
    if bits is not None and (not isinstance(bits, str) or set(bits) - {'0', '1'}):
        raise ValueError('Adapter bits must be a binary string or null')
    return {
        'status': 'ok' if bits is not None and len(bits) == 4096 else 'extraction_failed',
        'located_start_sample': located,
        'location_error_samples': error,
        'location_success': None if error is None else abs(error) <= tolerance,
        'correlation_peak': result.get('correlation_peak'),
        'matched_segments': result.get('matched_segments'),
        'direct_bits': result.get('direct_bits'),
        'recovered_bits': None if bits is None else len(bits),
    }


def bit_errors(recovered, original):
    if len(recovered) != 4096 or len(original) != 4096 or set(recovered + original) - {'0', '1'}:
        raise ValueError('BER requires two complete binary watermarks')
    errors = sum(a != b for a, b in zip(recovered, original))
    return errors, errors / 4096


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--dry-run', action='store_true', help='Validate inputs and show plan; no codec/Extract execution')
    args = parser.parse_args()
    config_path = Path(args.config).resolve()
    root = config_path.parent
    cfg = json.loads(config_path.read_text(encoding='utf-8-sig'))
    resolve = lambda p: (root / p).resolve()
    samples, crops = cfg['samples'], cfg['crops']
    if not samples or not crops:
        raise ValueError('Provide real samples and confirmed T01–T06 definitions in config first')
    tolerance = cfg.get('location_tolerance_samples', 0)
    if type(tolerance) is not int or tolerance < 0:
        raise ValueError('location_tolerance_samples must be a nonnegative integer')
    offsets = cfg.get('diagnostic_offsets_samples', [0])
    if not offsets or any(type(o) is not int for o in offsets) or len(offsets) != len(set(offsets)):
        raise ValueError('diagnostic_offsets_samples must be unique integers')
    names = [s['id'] for s in samples] + [c['id'] for c in crops]
    if any(not n or any(ch not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for ch in n) for n in names):
        raise ValueError('IDs must use ASCII letters, digits, underscore or hyphen')
    if len(set(s['id'] for s in samples)) != len(samples) or len(set(c['id'] for c in crops)) != len(crops):
        raise ValueError('Duplicate sample/crop IDs')
    for s in samples:
        for field in ['reference', 'marked', 'key', 'watermark_bits']:
            if not resolve(s[field]).is_file():
                raise ValueError(f'Missing {field}: {s[field]}')
        read_bits(resolve(s['watermark_bits']))
        if wav_info(resolve(s['reference'])) != wav_info(resolve(s['marked'])):
            raise ValueError('Reference and marked lengths differ')
    for c in crops:
        if type(c['start_sample']) is not int or type(c['end_sample']) is not int or not 0 <= c['start_sample'] < c['end_sample']:
            raise ValueError('Each crop needs integer start_sample < end_sample')
    conditions = cfg.get('conditions', ['baseline', 'mp3_320', 'mp3_192', 'mp3_128', 'mp3_64', 'mp3_32',
                                         'aac_128', 'aac_64', 'aac_32', 'resample_16000', 'resample_8000'])
    supported = {'baseline', 'mp3_320', 'mp3_192', 'mp3_128', 'mp3_64', 'mp3_32',
                 'aac_128', 'aac_64', 'aac_32', 'resample_16000', 'resample_8000', 'platform', 'local_video_control'}
    if not conditions or len(conditions) != len(set(conditions)) or set(conditions) - supported:
        raise ValueError('Invalid or duplicate conditions')
    if 'platform' in conditions or 'local_video_control' in conditions:
        for s in samples:
            wav_info(resolve(s['platform_wav']))
    for s in samples:
        for c in crops:
            n = wav_info(resolve(s['marked']))
            for offset in offsets:
                if not 0 <= c['start_sample'] + offset < c['end_sample'] + offset <= n:
                    raise ValueError('A crop/diagnostic offset exceeds marked audio bounds')
    count = len(samples) * len(crops) * len(conditions) * len(offsets)
    print(f'Validated plan: {count} Extract calls')
    if args.dry_run:
        return
    adapter_path = resolve(cfg['adapter'])
    spec = importlib.util.spec_from_file_location('a076_adapter', adapter_path)
    adapter = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(adapter_path.parent))
    spec.loader.exec_module(adapter)
    if not callable(getattr(adapter, 'extract', None)):
        raise ValueError('Adapter must define extract(reference, attacked, key)')
    ffmpeg, ffprobe = cfg.get('ffmpeg', 'ffmpeg'), cfg.get('ffprobe', 'ffprobe')
    timeout = cfg.get('codec_timeout_seconds', 300)
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    out = resolve(cfg.get('output', 'runs')) / run_id
    out.mkdir(parents=True, exist_ok=False)
    retain_wavs = cfg.get('retain_intermediate_wavs', True)
    metadata = {'run_id': run_id, 'config': cfg, 'python': sys.version,
                'adapter_sha256': sha256(adapter_path), 'commands': [], 'input_sha256': {}}
    for s in samples:
        for f in ['reference', 'marked', 'key', 'watermark_bits', 'platform_wav']:
            if f in s:
                metadata['input_sha256'][str(resolve(s[f]))] = sha256(resolve(s[f]))
    for binary in [b for b in [ffmpeg, ffprobe] if b]:
        run_command([binary, '-version'], metadata['commands'], timeout)
    (out / 'metadata.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    with (out / 'results.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for s in samples:
            original_bits = read_bits(resolve(s['watermark_bits']))
            for condition in conditions:
                if shutil.disk_usage(out).free < cfg.get('minimum_free_bytes', 32 * 1024 * 1024):
                    raise OSError('Insufficient free disk space; stopping before creating media files')
                folder = out / s['id'] / condition
                folder.mkdir(parents=True)
                logs, preparation_error = [], None
                try:
                    source = resolve(s['marked'])
                    decoded = folder / 'decoded.wav'
                    common = [ffmpeg, '-nostdin', '-y', '-hide_banner', '-i']
                    if condition == 'baseline':
                        decoded = source
                    elif condition in ['platform', 'local_video_control']:
                        decoded = resolve(s['platform_wav'])
                    else:
                        kind, rate = condition.split('_')
                        intermediate = folder / ('encoded.mp3' if kind == 'mp3' else 'encoded.m4a' if kind == 'aac' else 'downsampled.wav')
                        options = ['-ac', '1', '-ar', '44100']
                        if kind in ['mp3', 'aac']:
                            options += ['-c:a', 'libmp3lame' if kind == 'mp3' else 'aac', '-b:a', rate + 'k']
                        else:
                            options = ['-ac', '1', '-ar', rate, '-c:a', 'pcm_s16le']
                        run_command(common + [source, '-vn'] + options + [intermediate], logs, timeout)
                        if ffprobe:
                            run_command([ffprobe, '-v', 'error', '-show_format', '-show_streams', '-of', 'json', intermediate], logs, timeout)
                        run_command(common + [intermediate, '-vn', '-ac', '1', '-ar', '44100', '-c:a', 'pcm_s16le', decoded], logs, timeout)
                    wav_info(decoded)
                    if ffprobe:
                        run_command([ffprobe, '-v', 'error', '-show_format', '-show_streams', '-of', 'json', decoded], logs, timeout)
                    else:
                        logs.append({'note': 'ffprobe unavailable; ffmpeg encoding/decoding stderr retained; no ffprobe evidence'})
                except Exception as exc:
                    preparation_error = f'{type(exc).__name__}: {exc}'
                (folder / 'codec_log.json').write_text(json.dumps(logs, ensure_ascii=False, indent=2), encoding='utf-8')
                for crop in crops:
                    for offset in offsets:
                        start, end = crop['start_sample'] + offset, crop['end_sample'] + offset
                        name = f"{crop['id']}_offset_{offset}"
                        evidence = folder / (name + '.json')
                        row = dict.fromkeys(FIELDS)
                        row.update(run_id=run_id, date_utc=datetime.now(timezone.utc).isoformat(), sample=s['id'],
                                   condition=condition, crop=name, true_start_sample=start, true_end_sample=end,
                                   evidence=str(evidence.relative_to(out)))
                        details = {'offset_samples': offset}
                        try:
                            if preparation_error:
                                row['status'] = 'processing_failed'
                                raise RuntimeError(preparation_error)
                            attacked = folder / (name + '.wav')
                            crop_wav(decoded, attacked, start, end)
                            begin = time.perf_counter()
                            try:
                                result = adapter.extract(reference=resolve(s['reference']), attacked=attacked, key=resolve(s['key']))
                            finally:
                                row['extract_seconds'] = time.perf_counter() - begin
                            # Roundtrip enforces the adapter's JSON evidence contract.
                            details['extract'] = json.loads(json.dumps(result, allow_nan=False))
                            row.update(assess(result, start, tolerance))
                            if result.get('algorithm_error'):
                                row['error'] = str(result['algorithm_error'])
                            if row['status'] == 'ok':
                                row['error_bits'], row['ber'] = bit_errors(result['bits'], original_bits)
                        except Exception as exc:
                            row['status'] = row['status'] or 'extract_or_crop_failed'
                            row['error'] = f'{type(exc).__name__}: {exc}'
                        details['row'] = row
                        evidence.write_text(json.dumps(details, ensure_ascii=False, indent=2), encoding='utf-8')
                        writer.writerow(row)
                        stream.flush()
                        print(s['id'], condition, name, row['status'], row['ber'], flush=True)
                        if not retain_wavs:
                            keep = condition in cfg.get('retain_crop_conditions', []) and crop['id'] in cfg.get('retain_crop_ids', [])
                            if not keep:
                                (folder / (name + '.wav')).unlink(missing_ok=True)
                if not retain_wavs and decoded == folder / 'decoded.wav':
                    decoded.unlink(missing_ok=True)
    print(f'Results saved: {out}')


if __name__ == '__main__':
    main()
