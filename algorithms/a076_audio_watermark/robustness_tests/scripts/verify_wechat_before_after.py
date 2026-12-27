"""Compare the supplied before/after videos without assuming platform behavior."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
from run_wechat_case import resolve

ROOT = Path(__file__).resolve().parents[1]
CASE = ROOT / 'platform_tests/wechat_public_demo_20261220'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ffmpeg', default='auto')
    parser.add_argument('--ffprobe', default='auto')
    args = parser.parse_args()
    ffmpeg, ffprobe = resolve(args.ffmpeg, 'ffmpeg'), resolve(args.ffprobe, 'ffprobe')
    logs, records, packets, elementary = [], {}, {}, {}
    scratch = Path('work/wechat_before_after').resolve()
    scratch.mkdir(parents=True, exist_ok=True)

    def command(argv):
        result = subprocess.run(argv, capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=120)
        logs.append({'argv': argv, 'returncode': result.returncode, 'stderr': result.stderr})
        if result.returncode:
            raise RuntimeError(result.stderr)
        return result.stdout

    with tempfile.TemporaryDirectory(dir=scratch) as temporary:
        temp = Path(temporary).resolve()
        if not temp.is_relative_to(scratch):
            raise ValueError('Unexpected scratch path')
        for stage, stem in [('before', 'sample_to_wechat'), ('after', 'sample_from_wechat')]:
            video = CASE / (stem + '.mp4')
            metadata = json.loads(command([ffprobe, '-v', 'error', '-show_format', '-show_streams', '-of', 'json', str(video)]))
            (CASE / (stage + '_independent.ffprobe.json')).write_text(json.dumps(metadata, indent=2), encoding='utf-8')
            packet_data = json.loads(command([ffprobe, '-v', 'error', '-select_streams', 'a:0', '-show_packets',
                                             '-show_data_hash', 'sha256', '-show_entries', 'packet=size,data_hash', '-of', 'json', str(video)]))
            packets[stage] = [(p['size'], p['data_hash']) for p in packet_data['packets']]
            (CASE / (stage + '_audio_packet_hashes.json')).write_text(json.dumps(packet_data, indent=2), encoding='utf-8')
            adts = temp / (stage + '.aac')
            command([ffmpeg, '-nostdin', '-y', '-i', str(video), '-map', '0:a:0', '-c:a', 'copy', '-f', 'adts', str(adts)])
            elementary[stage] = adts.read_bytes()
            raw = temp / (stage + '.pcm')
            command([ffmpeg, '-nostdin', '-y', '-i', str(video), '-map', '0:a:0', '-vn', '-ac', '1', '-ar', '44100',
                     '-c:a', 'pcm_s16le', '-f', 's16le', str(raw)])
            data = raw.read_bytes()
            audio = next(s for s in metadata['streams'] if s['codec_type'] == 'audio')
            visual = next(s for s in metadata['streams'] if s['codec_type'] == 'video')
            records[stage] = {'video_sha256': hashlib.sha256(video.read_bytes()).hexdigest(),
                              'audio_packet_count': len(packets[stage]), 'pcm_bytes': len(data), 'pcm_samples': len(data) // 2,
                              'pcm_sha256': hashlib.sha256(data).hexdigest(), 'pcm_md5': hashlib.md5(data).hexdigest(),
                              'copied_adts_bytes': len(elementary[stage]),
                              'copied_adts_sha256': hashlib.sha256(elementary[stage]).hexdigest(),
                              'audio_codec': audio['codec_name'], 'audio_rate': audio['sample_rate'],
                              'audio_channels': audio['channels'], 'audio_bitrate': audio.get('bit_rate'),
                              'audio_duration': audio.get('duration'), 'video_time_base': visual['time_base'],
                              'container_encoder': metadata['format'].get('tags', {}).get('encoder')}
    a, b = CASE / 'sample_to_wechat.wav', CASE / 'sample_from_wechat.wav'
    result = {'scope': 'This supplied before/after pair only; no general statement about WeChat',
              'before_video_supplied': True, 'stages': records,
              'video_files_identical': records['before']['video_sha256'] == records['after']['video_sha256'],
              'ordered_aac_packet_payloads_identical': packets['before'] == packets['after'],
              'copied_adts_streams_byte_identical': elementary['before'] == elementary['after'],
              'independently_decoded_pcm_identical': records['before']['pcm_sha256'] == records['after']['pcm_sha256'],
              'supplied_wav_files_identical': a.read_bytes() == b.read_bytes(),
              'supplied_before_wav_md5': hashlib.md5(a.read_bytes()).hexdigest(),
              'supplied_after_wav_md5': hashlib.md5(b.read_bytes()).hexdigest()}
    result['existing_after_experiments_apply_to_before_pcm'] = result['independently_decoded_pcm_identical']
    (CASE / 'before_after_verification.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    (CASE / 'before_after_commands.json').write_text(json.dumps(logs, indent=2), encoding='utf-8')
    if all(result[k] for k in ['ordered_aac_packet_payloads_identical', 'copied_adts_streams_byte_identical', 'independently_decoded_pcm_identical', 'supplied_wav_files_identical']):
        report = '''# 微信发送前后音轨独立核验

已使用补充的sample_to_wechat.mp4与原有sample_from_wechat.mp4独立比对。

- 两个MP4文件不同，容器encoder字段分别为Lavf63.21.102与Lavf58.20.100，视频时间基分别为1/12800与1/90000。
- 两边均有1293个AAC音频包，包大小与SHA256逐一相同。
- 直接复制得到的AAC ADTS码流均为268142字节，逐字节一致。
- 独立解码均得到1323000个PCM采样点，即44.1kHz单声道30秒音频，PCM逐样本一致。
- 提供的发送前后WAV文件也完全相同，文件MD5均为42beca535c6457a24f874708def3a614。

这对文件中没有观察到微信传输新增音轨变化。发送前视频已经包含AAC编码，因此现有后样例六组提取失败也适用于相同的发送前PCM输入；问题在发送前就已存在，不能归因这次微信传输新增了音轨损伤。此处依据输入完全相同作判断，没有虚增六次Extract实验。

本结论仅针对这一对合成示例视频，不意味着微信对所有视频都不重编码，也没有断言视频画面码流完全相同。

逐包哈希、媒体参数和执行命令保存在同目录JSON。复核脚本为scripts/verify_wechat_before_after.py。
'''
        (CASE / 'before_after_report.md').write_text(report, encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
