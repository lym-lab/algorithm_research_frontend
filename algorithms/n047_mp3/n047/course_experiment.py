"""Isolated course experiments. Calibration records stay on the server."""

from pathlib import Path
import shutil
from subprocess import TimeoutExpired
from tempfile import TemporaryDirectory

from . import paper, paper_sync
from .mp3 import MP3Error, frames


def experiment(job, _service_key):
    operation, data, key = job
    # Bound memory for per-line spectra and reject non-MPEG input before FFmpeg.
    for index, frame in enumerate(frames(data)):
        if (index + 1) * 1152 > 21 * frame.rate:
            raise MP3Error('实验模式请使用 20 秒以内的 MP3 片段')
    ffmpeg = shutil.which('ffmpeg')
    if not ffmpeg:
        from imageio_ffmpeg import get_ffmpeg_exe
        ffmpeg = get_ffmpeg_exe()
    try:
        if operation == 'experiment_detect':
            if key['profile'] == paper.PROFILE:
                result = paper.detect(data, key)
            else:
                result = paper_sync.detect(data, key, same_encoder_profile=True, ffmpeg=ffmpeg)
            return None, {'profile': key['profile'], **result}, None
        with TemporaryDirectory(prefix='n047-course-') as tmp:
            source = Path(tmp) / 'input.mp3'
            recode = Path(tmp) / 'recode.mp3'
            source.write_bytes(data)
            if operation == 'paper_protect':
                paper.recompress(source, recode, ffmpeg)
                marked, key, stats = paper.protect(data, paper.calibrate(data, recode.read_bytes()))
            else:
                output = Path(tmp) / 'output.mp3'
                paper_sync.run_ffmpeg(ffmpeg, '-i', source, '-ar', '44100', '-ac', '2',
                                      '-c:a', 'libmp3lame', '-b:a', '128k', '-map_metadata', '-1', recode)
                key = paper_sync.embed(recode, output, ffmpeg)
                marked = output.read_bytes()
                stats = {'frames': key['feature_count'], 'payload_bits': key['payload_bits'],
                         'carrier_bits': len(key['positions']), 'normalized_input': True}
            return marked, {'profile': key['profile'], **stats}, key
    except (TimeoutExpired, OSError) as error:
        raise MP3Error('FFmpeg 处理超时或无法读写临时音频') from error


def experiment_message(report):
    if report['status'] == 'unverified':
        reason = {
            'synchronization_required': '物理位置失配，论文同步参数待确认',
            'audio_format_mismatch': '采样率或声道不同',
            'reencode_profile_required': '需要与保护时相同的编码配置',
            'watermark_recovery_failed': '未能恢复完整水印',
        }.get(report.get('reason'), '请核对实验编号和输入文件')
        return f'无法验证。{reason}。'
    text = '未检测到变化' if report['status'] == 'intact' else '检测到变化'
    if 'nc' in report:
        text += f"。NC {report['nc']:.4f}，特征 BER {report['ber']:.2%}"
    else:
        text += f"。已恢复水印，特征 BER {report['feature_ber']:.2%}"
    axis = '原音' if report.get('time_axis') == 'reference' else '待测音频'
    for item in report.get('intervals', [])[:3]:
        text += f"。{axis} {item['start_s']:.3f}–{item['end_s']:.3f} 秒"
    return text + '。'
