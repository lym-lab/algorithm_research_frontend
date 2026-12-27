"""Prepare the supplied real_audio archive and embed using the existing algorithm."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import wave
import zipfile
import shutil
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'algorithm_source'))
from watermark import read_wav, write_wav, read_bits, write_bits, embed, chaotic_mask
from crop_extract import m_sequence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--ffmpeg', required=True)
    parser.add_argument('--ffprobe', required=True)
    args = parser.parse_args()
    source = ROOT / 'user_audio_sources'
    source.mkdir(exist_ok=True)
    records = []
    commands = []
    mapping = [
        ('a01_speech', 'speech', 'real_audio/wav/real01_real01_speech.wav'),
        ('a02_music_vocal', 'music_vocal', 'real_audio/wav/real02_real02_music_vocal.wav'),
        ('a03_instrumental', 'instrumental', 'real_audio/original/real03_instrumental.wav'),
        ('a04_rain', 'rain', 'real_audio/wav/real03_real04_rain.wav'),
        ('a05_cafe', 'cafe', 'real_audio/wav/real04_real05_cafe.wav'),
    ]
    bits_file = ROOT / 'audio_real/smoke_watermark.txt'
    bits_file.parent.mkdir(parents=True, exist_ok=True)
    if not bits_file.exists():
        shutil.copyfile(ROOT.parents[2] / 'public/samples/a076_audio_watermark/watermark.txt', bits_file)
    bits = read_bits(bits_file)
    paired_key = bits ^ chaotic_mask() ^ m_sequence(np.ones(13, dtype=np.uint8))
    with zipfile.ZipFile(args.archive) as archive:
        if archive.testzip() is not None:
            raise ValueError('Archive CRC check failed')
        for sample_id, category, entry in mapping:
            data = archive.read(entry)
            raw = source / Path(entry).name
            raw.write_bytes(data)
            reference = ROOT / 'audio_real' / (sample_id + '.wav')
            command = [args.ffmpeg, '-nostdin', '-y', '-hide_banner', '-i', str(raw),
                       '-t', '30', '-vn', '-ac', '1', '-ar', '44100', '-c:a', 'pcm_s16le', str(reference)]
            result = subprocess.run(command, capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=300)
            commands.append({'argv': command, 'stdout': result.stdout, 'stderr': result.stderr, 'returncode': result.returncode})
            if result.returncode:
                raise RuntimeError(result.stderr)
            clean = read_wav(reference)
            if len(clean) != 30 * 44100:
                raise ValueError('Each real input must contain a full 30 seconds; no padding/looping is allowed')
            peak = float(np.max(np.abs(clean)))
            gain = 1.0
            clipping_precheck_failed = False
            try:
                marked = embed(clean, bits)
            except ValueError as exc:
                if 'PCM' not in str(exc):
                    raise
                clipping_precheck_failed = True
                gain = 0.7 / peak
                write_wav(reference, clean * gain)
                clean = read_wav(reference)
                marked = embed(clean, bits)
            marked_path = reference.with_name(sample_id + '_marked.wav')
            key_path = reference.with_name(sample_id + '_key.txt')
            write_wav(marked_path, marked)
            write_bits(key_path, paired_key)
            stored = read_wav(marked_path)
            probe = subprocess.run([args.ffprobe, '-v', 'error', '-show_format', '-show_streams', '-of', 'json', str(reference)],
                                   capture_output=True, text=True, encoding='utf-8', check=True)
            reference.with_suffix('.ffprobe.json').write_text(probe.stdout, encoding='utf-8')
            records.append({'id': sample_id, 'category_from_supplied_filename': category,
                            'archive_entry': entry, 'archive_entry_sha256': hashlib.sha256(data).hexdigest(),
                            'reference': str(reference.relative_to(ROOT)), 'marked': str(marked_path.relative_to(ROOT)),
                            'key': str(key_path.relative_to(ROOT)), 'watermark_bits': str(bits_file.relative_to(ROOT)),
                            'samples': len(clean), 'source_peak': peak, 'input_gain': gain,
                            'embedding_without_gain_would_clip': clipping_precheck_failed,
                            'marked_peak': float(np.max(np.abs(stored))),
                            'embedding_snr_db': float(10 * np.log10(np.sum(clean ** 2) / np.sum((stored - clean) ** 2))),
                            'hashes': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [reference, marked_path, key_path]}})
            print(sample_id, 'embedded', 'gain', gain, flush=True)
    (ROOT / 'real_samples_manifest.json').write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding='utf-8')
    (ROOT / 'user_preparation_commands.json').write_text(json.dumps(commands, ensure_ascii=False, indent=2), encoding='utf-8')
    manifest = ROOT / 'user_audio_archive_manifest.json'
    archive_digest = hashlib.sha256(args.archive.read_bytes()).hexdigest()
    if not manifest.exists() or json.loads(manifest.read_text(encoding='utf-8'))['archive_sha256'] != archive_digest:
        document = {'archive_path': str(args.archive.resolve()),
                    'archive_sha256': archive_digest,
                    'zip_crc_check_passed': True,
                    'files': [{'archive_entry': s['archive_entry'], 'sha256': s['archive_entry_sha256']} for s in records]}
        manifest.write_text(json.dumps(document, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
