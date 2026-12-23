"""R12-D: interactive attack testing using the original SS-TD extractor."""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import numpy as np
import pandas as pd
import soundfile as sf
import streamlit as st
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt, resample_poly
import imageio_ffmpeg
from frontend_extraction import read_pair, png_bytes
from frontend_embedding import wav_bytes
from src.extraction import extract_watermark
from src.metrics import ber, nc, psnr, pixel_accuracy, snr
from src.gain_compensation import compensate_gain

SR = 44100


def codec_attack(x, kind, bitrate):
    with TemporaryDirectory() as folder:
        p = Path(folder)
        source, decoded = p/'input.wav', p/'decoded.wav'
        target = p/('encoded.mp3' if kind == 'MP3' else 'encoded.m4a')
        sf.write(source, x, SR, subtype='PCM_16')
        codec = ['-c:a','libmp3lame'] if kind == 'MP3' else ['-c:a','aac','-profile:a','aac_low']
        ff = imageio_ffmpeg.get_ffmpeg_exe()
        for args in (['-i',str(source),*codec,'-b:a',f'{bitrate}k',str(target)],
                     ['-i',str(target),'-ac','1','-ar',str(SR),'-c:a','pcm_s16le',str(decoded)]):
            subprocess.run([ff,'-hide_banner','-loglevel','error','-nostdin','-y',*args],check=True,capture_output=True,timeout=90)
        y, sr = sf.read(decoded, dtype='float64')
        if sr != SR or y.ndim != 1: raise ValueError('解码音频格式不符。')
        return y


def apply_attack(x, kind, p):
    x = np.asarray(x, dtype=np.float64)
    if kind == '无攻击': return x.copy()
    if kind == '高斯噪声':
        z = np.random.default_rng(p['seed']).standard_normal(x.size)
        return x + z * (np.linalg.norm(x)/np.linalg.norm(z)) * 10**(-p['db']/20)
    if kind in ('MP3','AAC'): return codec_attack(x,kind,p['bitrate'])
    if kind == '低通滤波': return sosfiltfilt(butter(6,p['cutoff'],fs=SR,output='sos'),x)
    if kind == '重采样':
        from math import gcd
        rate=p['rate']; g=gcd(rate,SR)
        return resample_poly(resample_poly(x,rate//g,SR//g),SR//g,rate//g)
    if kind == '增益变化': return x*p['gain']
    if kind == '回声':
        d=int(round(p['delay']*SR/1000)); y=x.copy()
        if d<len(x): y[d:]+=p['decay']*x[:-d]
        return y
    if kind == '量化':
        q=2**(p['bits']-1)
        return np.clip(np.rint(x*q),-q,q-1)/q
    raise ValueError('未知攻击类型。')


def run_attack(r, kind, p):
    x,m=read_pair(r['wav'],r['metadata_bytes'])
    if kind in ('MP3','AAC') and r['subtype']!='PCM_16':
        raise ValueError('压缩实验请先生成PCM_16嵌入结果。')
    raw=apply_attack(x,kind,p)
    delta=len(raw)-len(x)
    y=np.pad(raw,(0,max(0,-delta)))[:len(x)]
    if not np.isfinite(y).all(): raise ValueError('攻击结果存在非有限值。')
    clips=int(np.count_nonzero((y < -1)|(y > 32767/32768)))
    subtype=p['subtype']
    if kind=='无攻击':
        blob=r['wav']; y=x.copy(); clips=0; subtype=r['subtype']
    else:
        blob=wav_bytes(y,SR,subtype)
        y,_=sf.read(BytesIO(blob),dtype='float64')
    recovered,details=extract_watermark(y,m,selected_indices=list(range(1,m['k']+1)),return_details=True)
    w=r['watermark']
    return dict(kind=kind,params=p.copy(),subtype=subtype,baseline=x,attacked=y,wav=blob,
                watermark=w,recovered=recovered,delta=delta,clips=clips,
                invalid=int(details['invalid_pixel_count']),exact=bool(np.array_equal(w,recovered)),
                metrics={'AttackSNR':snr(x,y),'TotalSNR':snr(r['original'],y),'BER':ber(w,recovered),
                         'NC':nc(w,recovered),'PSNR':psnr(w,recovered),'PixelAccuracy':pixel_accuracy(w,recovered)},
                baseline_metrics=r['metrics'].copy())


def fmt(v, digits=4):
    if np.isposinf(v): return '∞'
    if np.isneginf(v): return '-∞'
    if np.isnan(v): return '未定义'
    return f'{v:.{digits}f}'


def render_gain_comparison(r, a):
    st.divider()
    st.subheader('RMS增益补偿：原算法与改进算法对照')
    st.caption('仅针对全局正比例增益。参考RMS来自攻击前带水印文件；补偿后直接在浮点域提取，不再次量化。')
    ref = float(r['reference_rms'])
    received_rms = float(np.sqrt(np.mean(a['attacked'] ** 2)))
    if not np.isfinite(ref) or not np.isfinite(received_rms) or min(ref, received_rms) <= 1e-12:
        st.error('参考或接收信号RMS过小，无法可靠估计增益。')
        return
    try:
        _, metadata = read_pair(r['wav'], r['metadata_bytes'])
        corrected, estimated_gain = compensate_gain(a['attacked'].copy(), ref)
        corrected = np.asarray(corrected, dtype=np.float64)
        if corrected.shape != a['attacked'].shape or not np.isfinite(corrected).all() or not np.isfinite(estimated_gain) or estimated_gain <= 0:
            raise ValueError('补偿输出无效。')
        recovered, details = extract_watermark(corrected, metadata, selected_indices=list(range(1, metadata['k']+1)), return_details=True)
        w = a['watermark']
        after = {'BER':ber(w,recovered), 'NC':nc(w,recovered), 'PSNR':psnr(w,recovered), 'PixelAccuracy':pixel_accuracy(w,recovered), 'AttackSNR':snr(a['baseline'],corrected), 'TotalSNR':snr(r['original'],corrected)}
        exact = bool(np.array_equal(w,recovered))
        cols = st.columns(3)
        cols[0].metric('参考RMS', fmt(ref,8))
        cols[1].metric('接收RMS', fmt(received_rms,8))
        cols[2].metric('估计增益', fmt(estimated_gain,8))
        st.caption(f"模拟真实增益：{a['params']['gain']:g}（仅用于评价，不参与补偿计算）")
        if a['subtype']=='PCM_16' and a['clips']:
            st.warning('攻击阶段存在潜在削波，RMS补偿不能恢复已经丢失的波形信息。')
        c1,c2,c3=st.columns(3)
        c1.image(w,caption='原始水印',width=220)
        c2.image(a['recovered'],caption='补偿前恢复',width=220)
        c3.image(recovered,caption='补偿后恢复',width=220)
        before=a['metrics']
        st.dataframe(pd.DataFrame([{'指标':label,'补偿前':fmt(before[key],6),'补偿后':fmt(after[key],6)} for key,label in [('BER','BER'),('NC','NC'),('PSNR','PSNR (dB)'),('PixelAccuracy','像素准确率 (0–1)'),('AttackSNR','相对带水印音频 SNR (dB)'),('TotalSNR','相对原始载体 SNR (dB)')]]),hide_index=True)
        st.write(f"非法恢复值256：{a['invalid']} → {details['invalid_pixel_count']}")
        if exact: st.success('补偿后参考水印验证：像素完全一致。')
        else: st.warning('补偿后仍有恢复错误，请保留实际结果。')
        fig,ax=plt.subplots(figsize=(6,3))
        ax.bar(['Before compensation','After compensation'],[before['BER'],after['BER']]); ax.set_ylim(0,1); ax.set_ylabel('BER'); fig.tight_layout(); st.pyplot(fig); plt.close(fig)
        st.download_button('下载补偿后恢复水印PNG',png_bytes(recovered),'gain_corrected_watermark.png','image/png',key='gain_png')
        st.caption('补偿使用当前会话的参考RMS，原始NPZ格式不变；本功能不是通用攻击修复。')
    except Exception as e:
        st.error(f'增益补偿失败：{e}')


def render_attacks():
    st.title('音频攻击与鲁棒性测试')
    st.caption('原始SS-TD算法 · 固定前k张份额 · 不启用纠错或主动同步 · 增益攻击可选RMS补偿')
    r=st.session_state.get('embedding_result')
    if r is None:
        st.info('请先在水印嵌入页面执行一次嵌入，再返回此页。当前会话没有嵌入结果。')
        return
    st.write(f"当前载体：{len(r['marked'])/SR:.2f} 秒；水印：{r['watermark'].shape[0]}×{r['watermark'].shape[1]}；Alpha={r['alpha']}；门限=({r['k']},{r['n']})；格式={r['subtype']}")
    if not r['exact']: st.warning('当前嵌入基准已存在恢复错误，攻击结果需结合基准判断。')
    kind=st.selectbox('攻击类型',['无攻击','高斯噪声','MP3','AAC','低通滤波','重采样','增益变化','回声','量化'],key='atk_kind')
    p={}
    if kind=='高斯噪声':
        p['db']=st.selectbox('目标噪声SNR (dB)',[20,30,40,50],index=1)
        p['seed']=int(st.number_input('噪声随机种子',min_value=0,max_value=2147483647,value=1064))
    elif kind in ('MP3','AAC'):
        p['bitrate']=st.selectbox('编码码率 (kbps)',[64,128,192,320] if kind=='MP3' else [64,96,128,192,256],index=1)
    elif kind=='低通滤波': p['cutoff']=st.selectbox('截止频率 (Hz)',[4000,8000,12000,16000],index=1)
    elif kind=='重采样': p['rate']=st.selectbox('中间采样率 (Hz)',[8000,16000,22050],index=2)
    elif kind=='增益变化': p['gain']=st.selectbox('增益倍数',[0.25,0.5,0.8,1.,1.2,1.5],index=1)
    elif kind=='回声':
        p['delay']=st.selectbox('延迟 (ms)',[50,100],index=1)
        p['decay']=st.selectbox('衰减系数',[0.3,0.4],index=1)
    elif kind=='量化': p['bits']=st.selectbox('模拟量化位数',[8,12])
    p['subtype']=st.selectbox('攻击后保存格式',['PCM_16','FLOAT'],disabled=kind in ('MP3','AAC','无攻击'),key='atk_format') if kind not in ('MP3','AAC','无攻击') else r['subtype'] if kind=='无攻击' else 'PCM_16'
    st.caption('攻击以带水印文件为基准；长度不一致时仅末尾截断或补零。压缩使用FFmpeg实际编码解码。')
    # Result is bound to the exact embedding object and attack settings.
    from hashlib import sha256
    signature=(sha256(r['wav']+r['metadata_bytes']).hexdigest(),kind,tuple(sorted(p.items())))
    use_compensation = st.checkbox('同时进行RMS增益补偿对照', value=True, key='atk_gain_compare') if kind=='增益变化' else False
    if st.button('执行攻击与水印恢复',type='primary'):
        st.session_state.pop('attack_result',None)
        try:
            with st.spinner('正在模拟攻击并提取水印…'):
                result=run_attack(r,kind,p)
            st.session_state['attack_result']=(signature,result)
        except Exception as e: st.error(f'攻击测试失败：{e} (如为FFmpeg错误，请检查编码器及终端日志)')
    stored=st.session_state.get('attack_result')
    if stored is None or stored[0]!=signature: return
    a=stored[1]; m=a['metrics']
    st.subheader('攻击后恢复结果')
    for col,key in zip(st.columns(4),['BER','NC','PSNR','AttackSNR']):
        col.metric(key,fmt(m[key],6 if key in ('BER','NC') else 4)+(' dB' if key in ('PSNR','AttackSNR') else ''))
    st.write(f"像素准确率：{m['PixelAccuracy']:.2%}；非法恢复值256：{a['invalid']}；长度变化：{a['delta']}；潜在PCM16削波采样点：{a['clips']}")
    if a['exact']: st.success('参考水印验证：像素完全一致。')
    else: st.warning('参考水印验证：存在恢复错误。这是攻击实验结果，不代表程序运行失败。')
    l,h=st.columns(2)
    l.image(a['watermark'],caption='原始水印',width=220); h.image(a['recovered'],caption='攻击后恢复水印',width=220)
    l.audio(r['wav'],format='audio/wav'); l.caption('攻击前带水印音频')
    h.audio(a['wav'],format='audio/wav'); h.caption('攻击后音频')
    st.dataframe(pd.DataFrame([{'阶段':'攻击前','SNR（相对原始载体）':fmt(a['baseline_metrics']['SNR']),'BER':fmt(a['baseline_metrics']['BER'],6),'NC':fmt(a['baseline_metrics']['NC'],6)}, {'阶段':'攻击后','SNR（相对原始载体）':fmt(m['TotalSNR']),'BER':fmt(m['BER'],6),'NC':fmt(m['NC'],6)}]),hide_index=True)
    x,y=a['baseline'],a['attacked']; starts=np.arange(0,len(x),max(1,len(x)//2500))
    fig,axes=plt.subplots(3,1,figsize=(10,5),sharex=True)
    for ax,z,label in zip(axes,[x,y,y-x],['Before attack','After attack','Difference']):
        ax.fill_between(starts/SR,np.minimum.reduceat(z,starts),np.maximum.reduceat(z,starts),alpha=.7); ax.set_ylabel(label); ax.grid(alpha=.2)
    axes[-1].set_xlabel('Time (s)'); fig.tight_layout(); st.pyplot(fig); plt.close(fig)
    if kind=='增益变化' and use_compensation:
        render_gain_comparison(r, a)
    l,h=st.columns(2)
    l.download_button('下载攻击后WAV',a['wav'],'attacked.wav','audio/wav')
    h.download_button('下载恢复水印PNG',png_bytes(a['recovered']),'attacked_recovered.png','image/png')
    st.caption('AttackSNR以攻击前带水印音频为参考；TotalSNR以原始载体为参考。FLOAT超范围样本可能无法正常播放。')
