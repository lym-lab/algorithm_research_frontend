"""Generate figures and a Chinese comparison report from complete results only."""
import csv
import json
import zipfile
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from summarize_a48_b import OUT, ROOT, SEEDS, require, sha, write_json, table


def read(file):
    with (OUT/file).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def full(file):
    return [r for r in read(file) if r['scope']=='full']


def verify():
    counts={'summary.csv':42,'by_seed.csv':420,'by_recording.csv':840,
            'attack_summary.csv':60,'attack_by_seed.csv':600,'extended_summary.csv':120,
            'extended_by_seed.csv':1200,'test/summary.csv':17,'test/by_seed.csv':170,
            'timing.csv':60,'mos/quality.csv':41,'roundtrips.csv':50}
    for name,n in counts.items():
        require(len(read(name))==n,'Incorrect record count '+name)
    for name in ('attack_by_seed.csv','extended_by_seed.csv','by_seed.csv','test/by_seed.csv'):
        for r in read(name):
            n=588 if name.startswith('test') else 332 if r['scope']=='nonoverlap' else 344
            require(int(r['n'])==n and int(r['bits'])==1024*n and int(r['fp'])+int(r['fn'])==int(r['errors'])
                    and abs(float(r['ber'])+float(r['accuracy'])-1)<1e-9,'Metric mismatch in '+name)
    for r in read('attack_by_seed.csv'):
        require(not r['clean_error_delta'] or int(r['clean_error_delta'])==0,'Clean replay disagreement')
    reused=0
    for seed in SEEDS:
        for method in ('qim','ssaw','phase','neural'):
            a,b=[json.loads((OUT/group/method/f'seed{seed}.json').read_text(encoding='utf8'))
                 for group in ('robustness','extended')]
            require(a['complete'] and b['complete'],'Incomplete robustness scan')
            require(a['spec'].get('protocol') == 'a48-pcm16-prepost-v2' and
                    b['spec'].get('protocol') == 'a48-pcm16-prepost-v2',
                    'Unexpected attack protocol')
            require(a['spec'].get('alignment') == 'fixed_origin_no_receiver_resync' and
                    b['spec'].get('alignment') == 'fixed_origin_no_receiver_resync',
                    'Unexpected attack alignment')
            for x,y in zip(a['segments'],b['segments'],strict=True):
                require(x['target_digest']==y['target_digest'] and x['marked_digest']==y['marked_digest'],
                        'Different embedding in extended scan')
                if x.get('reused'):
                    require(x['id']!='freesound-686528','Reused corrected recording')
                    reused+=1
    counts['reused_neural_intervals']=reused
    counts['test_model_count']=len(list((OUT/'runs').glob('*/*/report.json')))
    write_json(OUT/'coverage.json',counts)
    return reused


CLASSIFICATION_FIELDS = ('accuracy', 'precision', 'recall', 'sensitivity',
                         'specificity', 'f1', 'fpr', 'fnr', 'mcc', 'kappa')


def _mean(row, metric):
    for key in (metric + '_mean', metric):
        if key in row and row[key] not in ('', None):
            return float(row[key])
    raise KeyError(metric)


def _pct(value):
    return f'{100.0 * float(value):.4f}'


def _rate(value, digits=4):
    return '—' if value in ('', None) else f'{float(value):.{digits}f}'


def write_classification():
    valid = {r['name']: r for r in full('summary.csv')}
    test = {r['name']: r for r in read('test/summary.csv')}
    attacks = {(r['name'], r['condition']): r for file in ('attack_summary.csv', 'extended_summary.csv')
               for r in full(file)}
    labels = ['accuracy', 'precision', 'recall', 'f1', 'sensitivity',
              'specificity', 'fpr', 'fnr', 'mcc', 'kappa']
    lines = ['# N038 · B 端分类指标附录', '',
             '每格为 10 个独立种子的均值（百分比字段以 % 表示；MCC/Kappa 为 0—1 原值）。'
             '完整逐种子记录见 `by_seed.csv` 与 `test/by_seed.csv`。', '',
             '## 验证集无攻击分类指标', '',
             '|方法|Accuracy %|Precision %|Recall %|F1 %|Sensitivity %|Specificity %|FPR %|FNR %|MCC|Kappa|',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name in test:
        row = valid.get(name) or attacks[(name, 'main')]
        cells = [name]
        for metric in labels:
            if metric in ('mcc', 'kappa'):
                cells.append(_rate(_mean(row, metric)))
            else:
                cells.append(_pct(_mean(row, metric)))
        lines.append('|' + '|'.join(cells) + '|')
    lines += ['', '## 测试集无攻击分类指标', '',
              '|方法|Accuracy %|Precision %|Recall %|F1 %|Sensitivity %|Specificity %|FPR %|FNR %|MCC|Kappa|',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name, row in test.items():
        cells = [name]
        for metric in labels:
            if metric in ('mcc', 'kappa'):
                cells.append(_rate(_mean(row, metric)))
            else:
                cells.append(_pct(_mean(row, metric)))
        lines.append('|' + '|'.join(cells) + '|')

    lines += ['', '## 验证集攻击分类指标（full，5 方法）', '',
              '论文表 8 只给出 MP3、时间尺度、滤波三组；下表同时给出扩展扰动。', '',
              '|条件|方法|Accuracy %|Precision %|Recall %|F1 %|',
              '|---|---|---:|---:|---:|---:|']
    condition_order = ('main', 'attack_mp3', 'attack_filter', 'attack_time_scale',
                       'noise30', 'noise20', 'noise10', 'gain_minus6', 'pitch_plus2',
                       'jitter_001', 'delete_05', 'mute_middle_05')
    for condition in condition_order:
        for name in ('a_local', 'dcnn', 'qim', 'phase', 'ssaw'):
            row = attacks.get((name, condition))
            if row is None:
                continue
            lines.append(f"|{condition}|{name}|{_pct(_mean(row, 'accuracy'))}|{_pct(_mean(row, 'precision'))}|"
                         f"{_pct(_mean(row, 'recall'))}|{_pct(_mean(row, 'f1'))}|")

    lines += ['', '## BER 均值、标准差与 95% 区间', '',
              '|方法|验证 BER % 均值 ± SD [95% CI]|测试 BER % 均值 ± SD [95% CI]|',
              '|---|---:|---:|']
    for name in [*test]:
        vr = valid.get(name) or attacks[(name, 'main')]
        tr = test[name]
        vber = float(vr['ber_mean']) if 'ber_mean' in vr else float(vr['ber'])
        vsd = float(vr['ber_sd']) if 'ber_sd' in vr else float(vr['sd'])
        vcell = (f"{100*vber:.6f} ± {100*vsd:.6f} "
                 f"[{100*float(vr['ci95_lo']):.6f}, {100*float(vr['ci95_hi']):.6f}]")
        tcell = (f"{100*float(tr['ber']):.6f} ± {100*float(tr['sd']):.6f} "
                 f"[{100*float(tr['ci95_lo']):.6f}, {100*float(tr['ci95_hi']):.6f}]")
        lines.append(f"|{name}|{vcell}|{tcell}|")
    lines += ['', '区间按 10 个种子的 t 分布计算，未截断；负下界不能解释为真实负误码率。'
                  '测试录音曾参与早期开发，故测试统计不是独立盲测。']
    (OUT/'CLASSIFICATION.md').write_text('\n'.join(lines) + '\n', encoding='utf8')


def write_budget():
    try:
        rows = read('budget/summary.csv')
    except FileNotFoundError:
        return
    primary = {r['name']: r for r in full('summary.csv')}
    groups = {}
    for row in rows:
        groups.setdefault(row['name'], []).append(row)
    lines = [
        '# N038 · 训练预算补充（验证集）', '',
        '主结果为了与 A 的正式 10 轮权重配对，固定使用 10 轮；本附录另外按论文的 '
        '10–100 轮、早停 patience=10 训练 T-B1 对照模型。这里只评估验证集，没有替换主结果，'
        '也没有重跑测试和攻击。', '',
        '|模型|主表固定 10 轮验证 BER %|论文预算验证 BER %|论文预算 Accuracy %|'
        '最佳 epoch 范围|平均训练秒|',
        '|---|---:|---:|---:|---|---:|',
    ]
    for name in ('cnn', 'dcnn', 'dnn', 'dbn'):
        values = groups.get(name, [])
        if not values:
            continue
        primary_ber = float(primary[name]['ber_mean']) * 100 if name in primary else None
        mean_ber = float(np.mean([float(r['ber']) for r in values])) * 100
        mean_acc = float(np.mean([float(r['accuracy']) for r in values])) * 100
        best = [int(float(r['best_epoch'])) for r in values]
        mean_time = float(np.mean([float(r['training_s']) for r in values]))
        lines.append(f"|{name}|{primary_ber:.6f}|{mean_ber:.6f}|{mean_acc:.4f}|"
                     f"{min(best)}–{max(best)}|{mean_time:.1f}|")
    lines += ['', '逐种子结果：', '',
              '|模型|seed|最佳 epoch|实际 epoch|训练秒|验证 BER %|Accuracy %|',
              '|---|---:|---:|---:|---:|---:|---:|']
    for row in sorted(rows, key=lambda r: (r['name'], int(r['seed']))):
        lines.append(f"|{row['name']}|{row['seed']}|{row['best_epoch']}|{row['epochs_completed']}|"
                     f"{float(row['training_s']):.1f}|{100*float(row['ber']):.6f}|"
                     f"{100*float(row['accuracy']):.4f}|")
    lines += ['', '论文的正式测试和攻击结果未使用这些补充权重。固定 10 轮与论文预算之间的差异'
                  '说明 DCNN 等对照在 10 轮下存在欠拟合；是否改用早停权重需要 A/B 共同冻结新的协议。']
    (OUT / 'BUDGET.md').write_text('\n'.join(lines) + '\n', encoding='utf8')


def write_security():
    rows = read('roundtrips.csv')
    grouped = {}
    for row in rows:
        grouped.setdefault(row['method'], []).append(row)
    lines = [
        '# N038 · B 端安全对照与不可复现边界', '',
        '本附录只记录可核验的功能、规格和协议边界，不把功能成功折算成论文的 "security level" 百分比。', '',
        '## B 端控制方法', '',
        '|方法|规格|消息字节|功能往返成功|平均秒|',
        '|---|---|---:|---:|---:|',
    ]
    specs = {
        'ecc-ecdh-aesgcm': 'secp256r1 ECDH + HKDF-SHA256 + AES-256-GCM；临时公钥65字节，包内含12字节nonce、32字节密文和16字节tag，设计上线格式约125字节',
        'rsa-oaep-aesgcm': 'RSA-2048 OAEP-SHA256 + AES-256-GCM；256字节约密钥封装，另12字节nonce、32字节密文和16字节tag，约316字节',
        'dh-x25519-aesgcm': 'X25519 + HKDF-SHA256 + AES-256-GCM；发送方临时公钥32字节，另12字节nonce、32字节密文和16字节tag，约92字节',
        'elgamal-rfc3526-group14': 'RFC 3526 2048-bit群；c1、c2各256字节，约512字节',
        'A48 project image generation + mapping': 'A 的实验性可逆映射；1,024位密文（128字节），private scalar 取值 1..65,520（N=65,521），约16位密钥空间',
    }
    for method, values in grouped.items():
        ok = sum(r['success'] == 'True' for r in values)
        mean = sum(float(r['seconds']) for r in values) / len(values)
        lines.append(f"|{method}|{specs.get(method, '见源码')}|{values[0]['bytes']}|{ok}/{len(values)}|{mean:.6f}|")
    lines += [
        '', '这些数字是当前本地实现的功能与规格，不是作者 BCC 的等价实现，也不是安全强度证明。', '',
        '## 论文安全表的边界', '',
        '- 论文表 4、5、12 的 "security level (%)" 给出了 96%/92%/91%/88%/84% 及攻击后的百分数，但没有给出归一化公式、有效密钥空间、攻击成功判据、攻击预算和伪随机源等可计算定义。',
        '- A 的 BCC 文件明确标注为研究用可逆坐标约定；其公开 scalar 域只有 65,520 个值，并允许简单密钥恢复。功能往返不能作为密码安全证据。',
        '- 因此 B 不生成同名的 96%/93.25% 等数值，也不把 ECC/RSA/DH/ElGamal 的功能结果填成作者表格。论文安全表在当前证据下维持 NA。',
        '- 需要 A 先提供可执行的 BCC 群运算、密钥生成、消息映射和安全度定义；B 才能做有意义的 brute-force/forgery/collision 协议对比。', '',
        '## 已报告的客观事实', '',
        '- B 自有的四个标准加密对照共 40 次功能往返全部成功；加上 A 的 10 次 A48 项目映射，`roundtrips.csv` 的 50 次全部成功。',
        '- 计时包含密钥生成，仅作本机趋势，不作为跨机器排名。',
        '- 论文攻击定义缺失本身是复现边界，不能用自造百分数替代。',
    ]
    (OUT / 'SECURITY.md').write_text('\n'.join(lines) + '\n', encoding='utf8')


def render():
    reuse=verify()
    write_classification()
    write_budget()
    write_security()
    valid={r['name']:r for r in full('summary.csv')}
    test={r['name']:r for r in read('test/summary.csv')}
    attacks={(r['name'],r['condition']):r for file in ('attack_summary.csv','extended_summary.csv')
             for r in full(file)}
    names=['a_local','dcnn','qim','phase','ssaw']
    labels=['A48','DCNN','QIM','Phase','SSAW']
    cond=['main','attack_mp3','attack_filter','attack_time_scale','noise30','noise20','noise10',
          'gain_minus6','pitch_plus2','jitter_001','delete_05','mute_middle_05']
    titles=['Clean','MP3 64 kbps','LPF 4 kHz','Speed 1.05x','Noise 30 dB','Noise 20 dB','Noise 10 dB',
            'Gain -6 dB','Pitch +2 st','Jitter 0.001','Delete 5%','Mute 5%']
    matrix=np.array([[100*float(attacks[n,c]['ber']) for n in names] for c in cond])
    fig,ax=plt.subplots(figsize=(8.4,7.2),layout='constrained')
    ax.imshow(matrix,cmap='YlGnBu',vmin=0,vmax=max(50,matrix.max()),aspect='auto')
    ax.set_xticks(range(len(names)),labels)
    ax.set_yticks(range(len(cond)),titles)
    ax.xaxis.tick_top()
    for (i,j),v in np.ndenumerate(matrix):
        ax.text(j,i,'<0.01' if 0<v<.01 else f'{v:.2f}',ha='center',va='center',
                color='white' if v>28 else '#112d43')
    ax.set_title('Validation BER (%)   /   10 seeds, 3,440 images per cell',pad=18)
    fig.savefig(OUT/'conditions.png',dpi=170)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4.6),layout='constrained')
    timing=read('timing.csv')
    for name in dict.fromkeys(r['name'] for r in timing):
        group=[r for r in timing if r['name']==name]
        for ax,key,title in zip(axes,['elapsed_s','peak_MiB'],['Elapsed time (s)','Sampled peak RSS (MiB)']):
            ax.plot([int(r['epoch']) for r in group],[float(r[key]) for r in group],'.-',label=name)
            ax.set(xlabel='Epoch',title=title)
            ax.grid(alpha=.22)
    axes[0].legend(ncol=2)
    fig.suptitle('Timing only   /   seed 121, concurrent CPU load')
    fig.savefig(OUT/'timing.png',dpi=160)
    plt.close(fig)
    lines=['# N038 · B 端实测结果','',
           '本报告按 A48 项目约定复现。原文未给出完整实现，以下均为本地实验值。','',
           '## 无扰动恢复','',
           '同一批权重在验证集和测试分组分别评估。表内 BER 以百分数表示。验证每项 3,440 幅，测试每项 5,880 幅。传统方法验证值来自同载荷扰动表的无攻击行。','',
           '|方法|验证 BER %|测试 BER %|测试误码 / 6,021,120|完整图像 / 5,880|测试配对 p|',
           '|---|---:|---:|---:|---:|---:|']
    for name,r in test.items():
        v=float(valid[name]['ber_mean']) if name in valid else float(attacks[name,'main']['ber'])
        p=f"{float(r['paired_p']):.4g}" if r['paired_p'] else '—'
        lines.append(f"|{name}|{100*v:.6f}|{100*float(r['ber']):.6f}|{r['errors']}|{r['exact_images']}|{p}|")
    lines.extend(['','配对单位是固定划分下的十个种子。A48 架构的 act_* 对照与 Adam 比较，论文表 11 对应的 DCNN 激活对照与 DCNN（ReLU）比较，其余方法与 A48 比较。双侧配对 t 检验未做多重校正，差值恒定时留空。置信区间按 t 分布计算，未截断。六条测试录音曾进入早期开发实验，故不能声称全项目独立盲测。',
                  'DBN/DNN 行为 v2 修正实现：A48 输入使用训练集全局标准化，DNN 首隐层与 DBN 两层隐层加入 batch normalization，DBN 使用两层 sigmoid belief layers 加 RBM 预训练；训练预算仍为 10 轮。旧版对照权重和结果保存在项目外 legacy 目录。','',
                  '### DCNN 激活消融（论文表 11 对应，10 轮预算）','',
                  '|DCNN 变体|验证 BER %|测试 BER %|验证 Accuracy %|测试 Accuracy %|平均训练秒|',
                  '|---|---:|---:|---:|---:|---:|'])
    activation_rows=[('dcnn','DCNN + ReLU'),('dcnn_act_swish','DCNN + Swish'),
                     ('dcnn_act_sigmoid','DCNN + sigmoid'),('dcnn_act_tanh','DCNN + tangent (tanh)')]
    for key,label in activation_rows:
        row_v=valid[key]; row_t=test[key]
        test_acc=row_t.get('accuracy_mean',row_t.get('accuracy'))
        lines.append(f"|{label}|{100*float(row_v['ber_mean']):.5f}|{100*float(row_t['ber']):.5f}|"
                     f"{100*float(row_v['accuracy_mean']):.3f}|{100*float(test_acc):.3f}|"
                     f"{float(row_v['training_mean_s']):.1f}|")
    lines.extend(['','以上为论文表 11 的 DCNN 对照行；论文中“tangent”按 tanh 候选解释，Proposed SC-SGELU-DCNN+SGELU 属于 A 端主方法。DCNN 基线的完整分类指标见 [CLASSIFICATION.md](CLASSIFICATION.md)。',
                  '本表没有复现论文表 11 的数值：本地 DCNN+Swish 较高，但 DCNN+ReLU 和 DCNN+sigmoid 明显更低；DCNN+sigmoid 在 10 轮训练中未明显超过随机，另做的单种子 42 轮早停诊断仍未改善。该负结果保留，不用调参后的数字替换。','',
                  '论文训练预算补充（10–100 轮、早停 patience=10）的验证集结果显示，CNN 从固定 10 轮的 3.277% BER 降到约 0.750%，DCNN 从 8.665% 降到约 2.721%；DNN/DBN 没有改善。详见 [BUDGET.md](BUDGET.md)。这只用于定位训练预算差异，没有替换主测试权重。','',
                  '## 验证集扰动','', '![各方法误码率](conditions.png)','',
                  '|条件|A48 完整图像 / 3,440|A48 BER %|DCNN BER %|QIM BER %|Phase BER %|SSAW BER %|',
                  '|---|---:|---:|---:|---:|---:|---:|'])
    for i,c in enumerate(cond):
        lines.append('|'+titles[i]+'|'+attacks['a_local',c]['exact_images']+'|'+'|'.join(f'{v:.5f}' for v in matrix[i])+'|')
    lines.extend(['','攻击协议为 `a48-pcm16-prepost-v2`：攻击前后统一做 A48 兼容 PCM16 量化（`floor(x*32768)/32768`）；基础扰动全部重算，不复用旧扫描。接收端仍使用固定起点，不做盲同步，因此时间尺度、抖动和随机删除的结果表示无同步恢复时的性能。','',
                  '## 单独计时','', '![耗时和内存](timing.png)','',
                  '同一台机器并发执行，单进程一个计算线程。RSS 为采样值，包含解释器与数据。此处只做种子 121 的趋势观察，未参与测试选模。','',
                  '## 音质和听评',''])
    q=read('mos/quality.csv')
    for k,label in [('snr_db','SNR (dB)'),('psnr_db','PSNR (dB)'),('lsd_db','LSD (dB)'),('pesq_wb','语音 PESQ-WB')]:
        values=[float(r[k]) for r in q if r[k]]
        lines.append(f'- {label} 在 {len(values)} 条可评分片段上的平均值为 {np.mean(values):.4f}。')
    lines.extend(['','听评材料取每条录音第 60 至 64 秒，含训练录音。上述客观指标不能替代真人评分。详见 [听评流程](../../docs/MOS.md)。','',
                  '## 安全对照与不可复现边界','',
                  'B 的 ECC/RSA/DH/ElGamal 功能往返、规格和论文安全表的不可复现边界见 [SECURITY.md](SECURITY.md)。论文表 4、5、12 的 security level 缺少可计算定义，BCC 仍是 A 的研究性可逆映射，因此不生成 96% 等数字。','',
                  '## 复现边界汇总','',
                  '- 论文未给出 DCNN/DBN/DNN 的完整结构、传统方法参数、攻击强度定义和安全百分数的计算公式；本报告中的所有实现选择均为本地解释，不能当作作者原始实现。',
                  '- A 的 BCC 是研究性可逆映射，论文安全表 4、5、12 维持 NA；B 的标准加密方法只报告功能、规格和往返耗时，不填造安全百分比。',
                  '- 当前测试使用的 6 条录音曾进入早期开发，因此不是独立盲测；B 没有新的独立录音集。',
                  '- 当前固定协议是 A48 的 29 条×4 秒训练、6 条验证，不是论文 41 条完整时长；扩充数据需要 A 冻结新协议。',
                  '- 变速、抖动和随机删除在接收端没有盲同步，结果表示无同步恢复时的性能；DCNN+sigmoid 和 SSAW 仍有明显低于论文的性能差距。',
                  '- 按用户要求，20 人 MOS 不在本轮范围内。','',
                  '方法参数、局限和历史差异见 [A48 实验记录](../../docs/A48_RESULTS.md)。'])
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    files=[]
    for folder in ('scripts','src','tests','configs','docs'):
        files.extend(p for p in (ROOT/folder).rglob('*') if p.is_file() and p.suffix in ('.md','.py','.yaml'))
    files.extend([ROOT/n for n in ['README.md','requirements.txt','pyproject.toml','data/a48_exact_manifest.csv',
                                   'data/manifest.csv','results/a48_import_receipt.json']])
    files.extend(p for p in OUT.rglob('*') if p.is_file() and p.suffix in ('.csv','.png','.md','.json')
                 and 'mos' not in p.parts and p.name!='finish.log')
    files.append(OUT/'mos/quality.csv')
    archive=ROOT/'N038_B_exact_results.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        hashes={}
        for path in sorted(files):
            name=path.relative_to(ROOT).as_posix()
            content=path.read_bytes()
            hashes[name]=sha(content)
            z.writestr(name,content)
        z.writestr('SHA256.json',json.dumps(hashes,indent=2))
    with zipfile.ZipFile(archive) as z:
        require(z.testzip() is None and all(sha(z.read(k))==v for k,v in hashes.items()),'Bad archive')
    print('Verified',len(files),'files',archive,flush=True)

if __name__=='__main__':
    render()
