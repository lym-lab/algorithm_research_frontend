"""Build the report from validated measured data, never from assumed outcomes."""
import csv
import json
from pathlib import Path
from datetime import datetime, timezone, timedelta

ROOT = Path(__file__).resolve().parents[1]


def rows(file):
    with file.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def main():
    verification = json.loads((ROOT / 'formal_verification.json').read_text())
    if verification['formal_cases'] != 330 or verification['processing_errors']:
        raise ValueError('A complete validated formal batch is required')
    summary = rows(ROOT / 'condition_summary.csv')
    data = rows(ROOT / 'results.csv')
    samples = json.loads((ROOT / 'real_samples_manifest.json').read_text(encoding='utf-8'))
    variant = json.loads((ROOT / 'variant_verification.json').read_text())
    v320 = variant['conditions']['mp3_320']
    extension_file = ROOT / 'variant_all_crops_verification.json'
    extension = json.loads(extension_file.read_text()) if extension_file.exists() else None
    extension_note = ''
    if extension:
        total = extension['total']
        extension_note = f"补充的 MP3 320 kbps 全六种裁剪对照共30对，原方法完整恢复 {total['original_full_recovery']}/30，候选方法 {total['candidate_full_recovery']}/30，其中 {total['candidate_zero_ber']}/30 恢复且 BER 为0。复用既有五个T04案例，另外新增25次提取，未将重复案例计为新样本。\n"
    archive = json.loads((ROOT / 'user_audio_archive_manifest.json').read_text(encoding='utf-8'))
    baseline_ok = sum(r['condition'] == 'baseline' and r['status'] == 'ok' for r in data)
    processed_ok = sum(r['condition'] != 'baseline' and r['status'] == 'ok' for r in data)
    names = {'a01_speech': '语音', 'a02_music_vocal': '有人声音乐', 'a03_instrumental': '纯音乐',
             'a04_rain': '雨声', 'a05_cafe': '咖啡馆声'}
    text = f'''# A076 真实音频鲁棒性评估

## 实验结论

本次使用成员 A 提供的 real_audio.zip 中五份真实音频输入，完成 11 种处理条件与 T01–T06 六种裁剪组合，共 330 组正式测试。未处理基线完整恢复 {baseline_ok}/30 组，其他处理完整恢复 {processed_ok}/300 组。完整恢复后的 BER 与无法恢复的失败状态分开记录；没有把失败任意赋值为 BER 100%。本结论仅适用于本次样本、参数和软件版本。

另行开展残差容差探索性对照，在 T04 和 MP3 320 kbps 条件下，完整恢复数由原方法的 {v320['original_full_recovery']}/5 变为候选方法的 {v320['candidate_full_recovery']}/5，其中 {v320['candidate_zero_ber']}/5 恢复且 BER 为 0。该结果来自同一批五份输入，仅适用于已测条件，没有独立留出验证。

{extension_note}

## 实现与评价范围

项目参考 M-Sequences and Sliding Window Based Audio Watermarking Robust Against Large-Scale Cropping Attacks，属于部分复现与系统验证。嵌入使用三层 Haar 小波、路径图变换和奇异值分解，通过修改奇异值写入信息；原实现嵌入强度为 0.002。正式 330 组主矩阵未调整嵌入强度、相关阈值 0.98、残差阈值 0.1 或原水印恢复逻辑；容差候选结果另列。

定位使用波形归一化相关与逐采样点 FFT 搜索，与论文完整特征匹配和滑动策略存在差异。提取需要无水印原始参考音频、待检测音频和配套密钥，属于非盲检测。原始 4096 位水印只在提取后用于核对错误位数。恢复对象是水印，不是被删除的声音。

## 数据与预处理

输入压缩包 SHA256 为 `{archive['archive_sha256']}`，CRC 检查通过。类别按组员提供的文件标签记录。压缩包有五份原始音频，但只有四份已转换的 WAV；纯音乐由原始 WAV 补取前 30 秒。其余四份使用已有 30 秒 WAV。全部统一为 44.1 kHz 单声道 16-bit PCM。

五份输入的 PCM 均核对为相应已供 WAV 的前 30 秒，没有循环、补静音或额外音量增益。使用同一份 64×64 二值水印，分别保存带水印 WAV 和配套密钥。部分上游原始素材已经过 MP3/AAC 编码，因此这里比较的是嵌入后新增处理的影响，不能称为所有源素材均来自无损录音。

| 样本 | 提供标签 | 标记音频峰值 | 嵌入能量 SNR dB |
|---|---|---:|---:|
'''
    for s in samples:
        text += f"| {s['id']} | {names[s['id']]} | {s['marked_peak']:.6f} | {s['embedding_snr_db']:.3f} |\n"
    text += '''
能量 SNR 只作辅助工程记录，不代替感知音质评价或主观听测。本次未证明水印不可感知，也没有将输入余量检查表述为已验证的音质改进。

## 实验设计

| 裁剪编号 | 保留区间 s | 保留长度 s |
|---|---|---:|
| T01 | 0–30 | 30 |
| T02 | 10–30 | 20 |
| T03 | 0–20 | 20 |
| T04 | 10–20 | 10 |
| T05 | 0–10 | 10 |
| T06 | 20–30 | 10 |

以上采用最新网页实验口径。旧命令行记录中 T02/T03 删除 5 秒的口径没有混入本批次。每段标记音频先处理再裁剪。MP3 使用 libmp3lame，目标码率为 320、192、128、64、32 kbps；AAC 使用原生 AAC，目标码率为 128、64、32 kbps；降采样使用 16 kHz 和 8 kHz，再升回 44.1 kHz。同一段音频的各处理组使用相同参考音频、水印、密钥及裁剪区间。

每组保存处理命令、工具版本、ffprobe 信息、输入哈希、提取耗时、匹配片段数、恢复前直接提取位数、恢复结果和 JSON 诊断证据。结果是这些确定性处理的一轮完整矩阵，不是 330 段独立录音，也不提供统计显著性或跨平台泛化保证。

## 正式恢复结果

| 条件 | 测试数 | 完整恢复数 | 提取失败数 | 完整恢复时 BER 范围 |
|---|---:|---:|---:|---|
'''
    for s in summary:
        ber = '无法计算' if not s['ber_min_when_recovered'] else f"{float(s['ber_min_when_recovered']):g}–{float(s['ber_max_when_recovered']):g}"
        text += f"| {s['condition']} | {s['tests']} | {s['full_recovery']} | {s['extraction_failed']} | {ber} |\n"
    text += '''
BER 为错误位数除以 4096，只有完整返回 4096 位时计算。主结果逐组数据见 results.csv，恢复比特和诊断 JSON 可据 evidence 列核对。数据检查已重新计算可用 BER、核对 330 个唯一组合，并确认输入哈希未变化；磁盘中断的早期批次已排除。

![恢复和起点诊断](figures/recovery_and_location.png)

## 定位与失败阶段

原算法输出每个通过筛选的参考段索引和片段内起点。新增诊断还保存每个参考段最高相关候选。候选相关值达到 0.98 后，以参考段起点减片段内位置得到裁剪起点估计，再取这些估计的中位数。该指标是新增可观测诊断，不是论文完整定位策略，也不表示所有候选均正确。

起点允许偏差预先设为 0 个采样点。无达阈值候选时记为未知，不把未知默认为定位成功或定位错误。最高相关值可能受周期性误匹配影响，因此同时保留候选数量和起点范围。

| 条件 | 起点估计正确 | 起点估计有偏差 | 无起点估计 | 相关筛选拒绝 | 残差筛选拒绝 | 恢复一致性拒绝 |
|---|---:|---:|---:|---:|---:|---:|
'''
    for s in summary:
        fields = ['location_correct', 'location_wrong', 'location_unknown', 'correlation_gate_failures', 'residual_gate_failures', 'reconstruction_failures']
        text += '| ' + s['condition'] + ' | ' + ' | '.join(s[k] for k in fields) + ' |\n'
    text += '''
这些是代码拒绝阶段的分类，并非对底层物理原因的最终证明。相关候选存在而残差筛选未通过的情况，应与没有相关候选分开分析。

![码率与相关值](figures/mp3_correlation.png)

图中每个值先取该组全部参考段中的最高相关值，再对同一音频六种裁剪取中位数。它不是每个片段的平均相关，也不能作为水印已恢复的证据。

## 固定片段偏移诊断

对五份音频的 T04 基线及 128 kbps MP3 条件，保持片段内容和裁剪区间不变，在原相关峰位置额外测试 -500、-300、-100、-1、0、1、100、300、500 个采样点。每个候选记录相关值、原公式最大逐位残差及是否同时通过两道阈值。此步骤不传入原始水印或真实裁剪起点来帮助定位。

| 样本 | 条件 | 相关达阈值候选数 | 原残差筛选通过数 | 测试偏移内最多通过数 |
|---|---|---:|---:|---:|
'''
    diagnostic_rows = []
    for row in data:
        if row['crop'] != 'T04_offset_0' or row['condition'] not in ['baseline', 'mp3_128']:
            continue
        proof = ROOT / row['evidence']
        residual = json.loads(proof.with_suffix('.residuals.json').read_text())
        alignment = json.loads(proof.with_suffix('.alignment.json').read_text())
        maximum = max(alignment['passes_per_offset'].values())
        text += f"| {row['sample']} | {row['condition']} | {residual['correlation_pass_count']} | {residual['residual_pass_count']} | {maximum} |\n"
        diagnostic_rows.append({'sample': row['sample'], 'condition': row['condition'], **residual,
                                'best_tested_offset_pass_count': maximum})
    (ROOT / 'diagnostics_summary.json').write_text(json.dumps(diagnostic_rows, indent=2), encoding='utf-8')
    text += '''
原位置与若干离散偏移的对比可用于检验简单整数延迟解释，但不是连续偏移的穷尽搜索，也未测试分数采样偏移或时间尺度变化。没有观察到有效修复时，不宣称精细对齐已提升鲁棒性。纠错码没有实施；另有单独的残差容差探索性对照，见下文。

## 全长起点对齐假设下的直接提取诊断

为了量化特征变化，另对全长音频调用上游第一阶段 watermark.extract，预先假设帧 0 对齐；解码尾部多出的采样仅按参考长度裁掉，过短则不补齐。这是独立诊断，不经过裁剪定位和 m 序列恢复，也不替代正式主流程结果。表中的数字不能当成 T04 或完整裁剪恢复流程的 BER。

| 样本 | 未处理 | MP3 320 | MP3 192 | MP3 128 | MP3 64 | MP3 32 |
|---|---:|---:|---:|---:|---:|---:|
'''
    direct = rows(ROOT / 'diagnostics/aligned_feature/aligned_direct_ber.csv')
    for sample in samples:
        text += '| ' + sample['id']
        for condition in ['baseline', 'mp3_320', 'mp3_192', 'mp3_128', 'mp3_64', 'mp3_32']:
            row = next(r for r in direct if r['sample'] == sample['id'] and r['condition'] == condition)
            text += ' | ' + (f"{float(row['aligned_direct_ber']):.6f}" if row['aligned_direct_ber'] else '无法计算')
        text += ' |\n'
    variant = json.loads((ROOT / 'variant_verification.json').read_text())
    text += '''
![直接提取诊断 BER](figures/aligned_direct_ber.png)

这组诊断说明可输出直接比特时的错误量，但无法单独区分编码延迟、特征幅值变化和量化误差的贡献。它没有给原主流程的失败样例虚构 BER。

## 残差容差的探索性对照

从误差诊断出发，单独将残差容差由 0.1 改为 0.3。嵌入音频、参考音频、密钥、相关阈值及水印恢复逻辑均保持相同。源代码差异见 algorithm_source/tolerance.patch。候选方法使用 adapter_tolerance.py，原方法仍使用 adapter_local.py，正式 330 组结果没有被候选结果覆盖。

五份真实音频仅在 T04 上比较未处理、MP3 320 和 MP3 128 三种条件，共 15 对同输入对照。该参数是同一批数据上的探索性选择，没有独立留出集，也没有部署到云端。

| 条件 | 原容差 0.1 完整恢复 | 候选容差 0.3 完整恢复 | 候选恢复且 BER 为 0 |
|---|---:|---:|---:|
'''
    for condition, value in variant['conditions'].items():
        text += f"| {condition} | {value['original_full_recovery']}/5 | {value['candidate_full_recovery']}/5 | {value['candidate_zero_ber']}/5 |\n"
    text += f"\n另做五个未嵌入水印的原始音频 T04 对照，候选方法完整输出 {variant['negative_full_outputs']}/5。该小规模阴性检查不能作为一般误接受率保证。\n"
    text += '''
这项对照只反映本次参数、样本和选定条件的恢复能力。不能据此宣称解决低码率压缩、全部裁剪或其他音频。容差放宽可能引入更多不可靠候选，后续需要更多样本和负例验证。逐样本结果见 variant_comparison.csv，未把无法恢复与非零 BER 混为一谈。

![探索性容差对照](figures/residual_tolerance_comparison.png)

'''
    if extension:
        text += '''
## 320 kbps 全六种裁剪补充对照

为检验初步改善是否仅限中间片段，另补测T01、T02、T03、T05、T06，共25次候选方法提取，与已测五个T04案例组合成30对。原方法数据直接取正式330组中的同条件记录，不重复改变输入或重做嵌入。每对编码MP3的SHA256一致，相关值也核对一致。

| 裁剪 | 原方法完整恢复 | 候选完整恢复 | 候选恢复且 BER 为0 |
|---|---:|---:|---:|
'''
        for crop, value in extension['by_crop'].items():
            text += f"| {crop} | {value['original_full_recovery']}/5 | {value['candidate_full_recovery']}/5 | {value['candidate_zero_ber']}/5 |\n"
        text += '''
该补充扩大了同一码率下的裁剪覆盖范围，仍只使用原来五份音频，不是新音频留出验证。不能外推到其他码率、其他录音或微信处理。完整记录见 variant_all_crops_comparison.csv。

![全六种裁剪对照](figures/residual_tolerance_all_crops.png)
'''
    text += '''

## 视频封装和微信平台边界

已生成带水印音频与静态图组成的 MP4，并完成本地封装前后的 ffprobe 记录和提取对照。该 MP4 的音轨已经过 AAC 编码，必须将本地封装损失与微信再次处理分开。准备好的视频、配置和记录位于 platform_tests。

'''
    control_files = sorted((ROOT / 'platform_tests').glob('a01_speech_prepare_*/results/*/results.csv'))
    if control_files:
        control = rows(control_files[-1])
        if len(control) == 6:
            recovered = sum(r['status'] == 'ok' for r in control)
            text += f"语音样本的本地视频封装对照已实测六组裁剪，完整输出 {recovered}/6。对应未封装标记 WAV 的原方法基线为 6/6 且 BER 为 0。这组结果描述本地 MP4/AAC 封装，不是微信传输结果。\n\n"
    text += '''

'''
    platform_case = ROOT / 'platform_tests/wechat_public_demo_20261220'
    if (platform_case / 'platform_verification.json').exists():
        platform = json.loads((platform_case / 'platform_verification.json').read_text())
        text += '''
成员A随后提供了实际微信保存的视频、提取WAV、原始参考音频、密钥及前后ffprobe文本。参考音频和密钥匹配仓库合成示例，因此这项平台案例与五份真实音频矩阵分开统计。独立检查确认AAC LC音轨约69.037kbps、44.1kHz、单声道，音轨30秒；画面31.76秒。B重新解码的PCM与所给30秒WAV逐采样一致。

| 同一合成示例条件 | 裁剪组数 | 正确完整恢复 |
|---|---:|---:|
'''
        for condition, value in platform['conditions'].items():
            text += f"| {condition} | {value['cases']} | {value['full_recovery']} |\n"
        text += '''
微信保存后样例的六组均未恢复完整水印，通过原残差筛选的片段数和筛选后直接提取位数均为0，因此筛选后部分BER与完整水印BER均无法计算。相关候选段数和筛选前推算位数另列CSV，不当作已经有效提取的水印位。候选中位数在T05/T06有周期性误匹配；未处理基线经残差筛选后仍能正确恢复，故候选中位数不是最终定位成功率。

A随后提供发送前视频及WAV。B已独立比对：前后1293个AAC包的大小与SHA256逐一相同，复制出的ADTS码流逐字节相同，独立解码的30秒PCM相同，提供的前后WAV文件相同。视频文件本身不同，容器encoder及视频时间基不同。核验记录见该案例目录的before_after_verification.json。

因此，这对文件的音轨未观察到传输新增变化；后样例六组提取结果同样适用于发送前相同PCM输入，未重复计为新增实验。发送前视频已是AAC编码，提取问题在发送前就已存在，不能归因本次微信传输新增了音轨损伤。该结论不能推广到其他微信视频。本次只测一份合成示例视频，尚未将五份真实音频逐一经微信测试。

详细六行结果、同一示例AAC64对照及部分位诊断见 [微信案例报告](platform_tests/wechat_public_demo_20261220/wechat_case_report.md)，原始输出和A的文字交接截图已归档。AAC64是本机目标64kbps，不能仅凭约69kbps平台音轨与之不同就作码率或平台因果解释。
'''
    else:
        text += '真实微信测试仍待实际保存后输入。本地封装或模拟压缩不作为微信结果。\n'
    text += '''

## HTTP 接入验证

另以本地回环 HTTP 验证已有 server.py 的健康检查、真实音频嵌入、结果下载和 T04 提取。嵌入下载的 WAV 与本地生成文件逐字节一致；Extract 请求不传原始水印，客户端在下载恢复结果后才核对 BER。实测记录见 http_verification.json。探索性容差方法没有部署到服务器。

'''
    cloud_file = ROOT / 'cloud_functional_check.json'
    if cloud_file.exists():
        cloud = json.loads(cloud_file.read_text(encoding='utf-8'))
        when = datetime.fromisoformat(cloud['checked_at_utc']).astimezone(timezone(timedelta(hours=8))).strftime('%Y-%m-%d %H:%M:%S')
        if cloud.get('passed'):
            text += f"北京时间 {when}，公网服务使用仓库公开合成示例完成 T04 提取与结果下载，恢复 {cloud['restored_bits']} 位，BER 为 {cloud['ber']:g}。健康端点也已检查。本次真实录音未上传云端。记录见 cloud_functional_check.json 与 cloud_health_check.json。单次成功只证明记录时刻的该案例可用，汇报当天仍应复查。\n"
        else:
            text += '本次公网功能复查没有成功，不能确认完整云端链路可用；详情见 cloud_functional_check.json。\n'
    text += '''

## 可复现性与局限

正式算法运行使用 Python 3.12.14、NumPy 2.3.5；确切 ffmpeg、ffprobe 版本及命令见逐运行 metadata 和日志。图表只读取已保存的 CSV；绘图库运行环境不参与算法计算。并发进程数为 2，逐次耗时包含同机负载影响，不能直接当作独立性能基准。

实验采用五份输入和一份固定水印，未系统验证所有音频类别、随机水印、压缩器版本、裁剪比例或平台版本。音质只记录嵌入能量 SNR，感知质量尚未系统完成。当前是部分复现、非盲提取，没有已验证的通用改进方案。云端检查不保证后续持续可用。历史合成音频结果单独保留，不与正式真实音频数据合并。

实验脚本与整理使用 AI 辅助。技术结论应由组员结合 CSV、输入文件和运行日志核对；课程提交不应仅保留摘要而省略代码和证据。
'''
    (ROOT / 'robustness_report.md').write_text(text, encoding='utf-8')
    print(ROOT / 'robustness_report.md')


if __name__ == '__main__':
    main()
