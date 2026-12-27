"""Report the supplied WeChat case and same-demo baseline/AAC64 controls.

Full recovery and partial-bit diagnostics have separate denominators. The
original watermark is used only after bit inference, never by Extract.
"""
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CASE = ROOT / 'platform_tests/wechat_public_demo_20261220'
sys.path.insert(0, str(ROOT / 'algorithm_source'))
from watermark import read_wav, read_bits, segment_length, graph_basis, transform, STRENGTH, BITS_PER_SEGMENT, chaotic_mask


def read(file):
    with file.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def main():
    before_file = CASE / 'before_after_verification.json'
    before = json.loads(before_file.read_text()) if before_file.exists() else None
    if not before or not all(before[k] for k in ['ordered_aac_packet_payloads_identical', 'copied_adts_streams_byte_identical', 'independently_decoded_pcm_identical', 'supplied_wav_files_identical']):
        raise ValueError('Verify this supplied before/after pair before generating its identical-audio conclusion')
    reference = read_wav(CASE / 'original.wav')
    length, basis = segment_length(reference), graph_basis()
    mask = chaotic_mask()
    files = sorted((CASE / 'original_method_runs').glob('*/results.csv'))[-1:]
    files += sorted((CASE / 'same_sample_controls').glob('*/results.csv'))[-1:]
    if len(files) != 2:
        raise ValueError('Both actual-input and same-sample control runs are required')
    combined = []
    for file in files:
        for row in read(file):
            proof = file.parent / row['evidence'].replace('\\', '/')
            document = json.loads(proof.read_text(encoding='utf-8'))
            if row['status'] not in {'ok', 'extraction_failed'}:
                raise ValueError(f'Processing error, not a robustness result: {row["error"]}')
            clip = read_wav(proof.with_suffix('.wav'))
            diagnostics = document['extract']['diagnostics']
            accepted = {m['segment'] for m in diagnostics['matches']}
            inferred = []
            for match in diagnostics['correlation_candidates']:
                if match['correlation'] < 0.98:
                    continue
                index, position = match['segment'], match['sample']
                clean, _ = transform(reference[index * length:(index + 1) * length], basis)
                changed, _ = transform(clip[position:position + length], basis)
                delta = (np.linalg.svd(changed, compute_uv=False) - np.linalg.svd(clean, compute_uv=False)) / STRENGTH
                delta -= 2 * np.arange(BITS_PER_SEGMENT - 1, -1, -1)
                start = index * BITS_PER_SEGMENT
                unmasked = (delta >= 0.5).astype(np.uint8) ^ mask[start:start + BITS_PER_SEGMENT]
                inferred.append({'segment': index, 'sample': position, 'correlation': match['correlation'],
                                 'passed_original_filter': index in accepted,
                                 'direct_unmasked_bits': ''.join(str(int(b)) for b in unmasked),
                                 'max_bit_residual': float(np.max(np.minimum(np.abs(delta), np.abs(delta - 1))))})
            # Only now load the expected watermark to score inferred bits.
            expected = read_bits(CASE / 'expected_watermark.txt')
            pre_errors = post_errors = post_bits = 0
            for measured in inferred:
                start = measured['segment'] * BITS_PER_SEGMENT
                bits = np.array(list(measured['direct_unmasked_bits']), dtype=np.uint8)
                errors = int(np.count_nonzero(bits != expected[start:start + BITS_PER_SEGMENT]))
                measured['error_bits_for_scoring_only'] = errors
                pre_errors += errors
                if measured['passed_original_filter']:
                    post_errors += errors
                    post_bits += BITS_PER_SEGMENT
            if post_bits != int(row['direct_bits']) or len(accepted) != int(row['matched_segments']):
                raise ValueError('Partial diagnostic counts do not match Extract')
            pre_bits = len(inferred) * BITS_PER_SEGMENT
            accepted_offsets = sorted(m['segment'] * length - m['sample'] for m in diagnostics['matches'])
            accepted_origin = accepted_offsets[len(accepted_offsets) // 2] if accepted_offsets else None
            accepted_error = accepted_origin - int(row['true_start_sample']) if accepted_origin is not None else None
            if row['status'] == 'ok':
                bits = document['extract']['bits']
                truth = ''.join(str(int(b)) for b in expected)
                errors = sum(a != b for a, b in zip(bits, truth))
                if len(bits) != 4096 or errors / 4096 != float(row['ber']):
                    raise ValueError('Full BER mismatch')
            elif row['ber']:
                raise ValueError('Failed recovery must have blank full BER')
            record = {'condition': row['condition'], 'crop': row['crop'],
                      'true_start_sample': row['true_start_sample'], 'true_end_sample': row['true_end_sample'],
                      'location_success': row['location_success'], 'location_error_samples': row['location_error_samples'],
                      'prefilter_candidate_origin_success': row['location_success'],
                      'prefilter_candidate_origin_error_samples': row['location_error_samples'],
                      'postfilter_origin_estimate_sample': accepted_origin if accepted_origin is not None else '',
                      'postfilter_origin_error_samples': accepted_error if accepted_error is not None else '',
                      'postfilter_origin_success': accepted_error == 0 if accepted_error is not None else '',
                      'correlation_peak': row['correlation_peak'], 'correlation_matched_segments': len(inferred),
                      'passed_filter_segments': len(accepted), 'program_matched_segments': row['matched_segments'],
                      'prefilter_inferred_bits': pre_bits, 'prefilter_error_bits': pre_errors if pre_bits else '',
                      'prefilter_ber': pre_errors / pre_bits if pre_bits else '',
                      'accepted_direct_bits': post_bits, 'accepted_error_bits': post_errors if post_bits else '',
                      'accepted_partial_ber': post_errors / post_bits if post_bits else '',
                      'complete_output': row['status'] == 'ok',
                      'correct_full_recovery': row['status'] == 'ok' and float(row['ber']) == 0,
                      'full_error_bits': row['error_bits'], 'full_ber': row['ber'],
                      'extract_seconds': row['extract_seconds'], 'status': row['status'], 'error': row['error'],
                      'evidence': proof.relative_to(ROOT).as_posix()}
            proof.with_suffix('.partial_bits.json').write_text(json.dumps({'row': record, 'inferred_segments': inferred}, indent=2), encoding='utf-8')
            combined.append(record)
    expected_cases = {(c, f'T{i:02d}_offset_0') for c in ['baseline', 'aac_64', 'platform'] for i in range(1, 7)}
    if len(combined) != 18 or {(r['condition'], r['crop']) for r in combined} != expected_cases:
        raise ValueError('Expected 18 unique cases')
    combined.sort(key=lambda r: (['baseline', 'aac_64', 'platform'].index(r['condition']), r['crop']))
    for name, data in [('wechat_and_aac64_comparison.csv', combined), ('wechat_results.csv', [r for r in combined if r['condition'] == 'platform'])]:
        with (CASE / name).open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    verification = {'case': 'A supplied repository synthetic demo', 'actual_saved_video_cases': 6,
                    'same_sample_control_cases': 12, 'media_input_pcm_independently_matched': json.loads((CASE / 'input_verification.json').read_text())['supplied_pcm_equals_redecoded_prefix'],
                    'conditions': {c: {'cases': 6, 'full_recovery': sum(r['correct_full_recovery'] for r in combined if r['condition'] == c),
                                       'prefilter_candidate_origin_correct': sum(r['location_success'] == 'True' for r in combined if r['condition'] == c),
                                       'postfilter_origin_correct': sum(r['postfilter_origin_success'] is True for r in combined if r['condition'] == c),
                                       'postfilter_origin_unknown': sum(r['postfilter_origin_success'] == '' for r in combined if r['condition'] == c)}
                                   for c in ['baseline', 'aac_64', 'platform']},
                    'before_video_available_for_independent_comparison': bool(before),
                    'before_after_pcm_independently_identical': before['independently_decoded_pcm_identical'] if before else None,
                    'before_after_aac_independently_identical': before['copied_adts_streams_byte_identical'] if before else None,
                    'not_merged_into_real_audio_330': True}
    (CASE / 'platform_verification.json').write_text(json.dumps(verification, indent=2), encoding='utf-8')
    chinese = []
    for r in combined:
        if r['condition'] != 'platform':
            continue
        shown = lambda value: '无法计算' if value == '' else value
        chinese.append({'裁剪编号': r['crop'][:3], '保留起点采样': r['true_start_sample'], '保留终点采样不含': r['true_end_sample'],
                        '筛选前候选起点估计正确': '是' if r['location_success'] == 'True' else '否' if r['location_success'] == 'False' else '未知',
                        '筛选前候选起点偏差采样': shown(r['location_error_samples']),
                        '相关候选段数': r['correlation_matched_segments'], '通过残差筛选段数即原matched_segments': r['passed_filter_segments'],
                        '筛选后有效起点偏差采样': shown(r['postfilter_origin_error_samples']),
                        '筛选前候选推算位数': r['prefilter_inferred_bits'], '筛选前候选错误位数': shown(r['prefilter_error_bits']),
                        '筛选前候选误码率非完整BER': shown(r['prefilter_ber']),
                        '筛选后直接提取位数': r['accepted_direct_bits'], '筛选后错误位数': shown(r['accepted_error_bits']),
                        '筛选后部分BER': shown(r['accepted_partial_ber']), '正确完整恢复': '是' if r['correct_full_recovery'] else '否',
                        '完整水印BER': shown(r['full_ber']), 'Extract耗时秒': r['extract_seconds']})
    with (CASE / '微信六组结果_中文.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(chinese[0]))
        writer.writeheader()
        writer.writerows(chinese)
    text = '''# 微信保存样例与同音频 AAC 对照

输入由成员A提供，原始音频与密钥逐字节匹配仓库合成示例，因此使用该示例的配套4096位原始水印作提取后核对。本例不是五份真实音频的微信测试，未混入正式330组。

独立ffprobe确认保存后视频的音轨为AAC LC、44.1kHz、单声道、约69.037kbps，音轨30秒；视频画面时长31.76秒。裁剪以音轨采样点为准。重新从MP4解码得到的PCM与A提供的WAV完全一致，共1,323,000个采样点。

A随后补充发送前MP4和WAV，B已独立核验：1293个AAC包的大小和SHA256逐一相同，复制出的ADTS码流逐字节相同，独立解码的30秒PCM也相同，A提供的前后WAV文件相同。视频文件本身不同，容器encoder字段及视频时间基不同。详细命令与哈希见before_after_verification.json和before_after_commands.json。

这对文件中未观察到音轨变化；现有后样例提取结果同样适用于发送前相同PCM输入。这是输入相同得出的结论，不另计为新增六次Extract实验。问题在发送前已存在，不能归因这次微信传输新增了音轨损伤。附图仍只是A的文字交接说明，不是B录制的发送过程；不据此推断微信在其他视频上一定或从不重新编码。

## 原方法逐裁剪结果

| 裁剪 | 筛选前候选起点偏差 采样点 | 相关候选段数 | 通过残差筛选段数 | 筛选后有效起点偏差 | 筛选后直接位数 | 筛选后错误位数 | 筛选后BER | 完整恢复 | 完整BER |
|---|---:|---:|---:|---|---:|---:|---|---|---|
'''
    for r in combined:
        if r['condition'] != 'platform':
            continue
        display = lambda v: '无法计算' if v == '' else str(v)
        text += f"| {r['crop'][:3]} | {r['location_error_samples'] or '未知'} | {r['correlation_matched_segments']} | {r['passed_filter_segments']} | {display(r['postfilter_origin_error_samples'])} | {r['accepted_direct_bits']} | {display(r['accepted_error_bits'])} | {display(r['accepted_partial_ber'])} | {'是' if r['correct_full_recovery'] else '否'} | {display(r['full_ber'])} |\n"
    text += '''
“相关候选段数”指相关值达到0.98的参考段数量；“通过残差筛选段数”才对应原程序matched_segments。筛选后直接位数对应原程序direct_bits/extracted_bits。没有筛选后位时，错误位数和BER均无法计算，不记0，也不记100%。筛选前候选推算位数及错误量另列CSV；它包含可能误匹配的候选，不能当作完整恢复BER。

候选起点是筛选前相关候选的中位数，只作诊断；有效起点则由通过筛选的匹配记录估计。原始未处理基线的T05和T06也有候选起点偏差，但经过残差筛选后有效起点正确，且均恢复水印。这说明不能把候选中位数错误直接等同于整个算法定位失败。微信样例没有通过筛选的匹配段，因此无法确认最终有效定位。

## 同一示例的控制变量对照

| 条件 | 裁剪组数 | 正确完整恢复数 |
|---|---:|---:|
'''
    for c in ['baseline', 'aac_64', 'platform']:
        text += f"| {c} | 6 | {verification['conditions'][c]['full_recovery']} |\n"
    text += '''
baseline与AAC64均使用相同参考音频、带水印样例、密钥和T01–T06区间。AAC64为本机编码器目标64kbps；平台样例为A工具生成并经微信保存的约69kbps音轨，编码器版本及实际码率不同，不能把差异仅归因码率或微信重编码。历史AAC结果使用不同音频时也不能直接当作本例对照。

原始输出、每段相关候选、部分位诊断及处理命令均保留；wechat_results.csv为给A的六行结果，wechat_and_aac64_comparison.csv含18行完整对照。
'''
    (CASE / 'wechat_case_report.md').write_text(text, encoding='utf-8')
    print(json.dumps(verification, indent=2))


if __name__ == '__main__':
    main()
