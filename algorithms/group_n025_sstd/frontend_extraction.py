"""R12-C independent extraction page; original src modules unchanged."""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from hashlib import sha256
from zipfile import ZipFile
import numpy as np
import soundfile as sf
import streamlit as st
from PIL import Image
from src.metadata import load_metadata
from src.extraction import extract_watermark
from src.metrics import ber, nc, psnr, pixel_accuracy

SR = 44100
MAX_SECONDS = 60

def read_pair(wav, aux):
    if len(aux) > 32*1024**2:
        raise ValueError('NPZ文件超过32 MiB。')
    with ZipFile(BytesIO(aux)) as z:
        if sum(i.file_size for i in z.infolist()) > 64*1024**2 or len(z.infolist()) > 30:
            raise ValueError('NPZ解压大小或成员数量超限。')
    with sf.SoundFile(BytesIO(wav)) as f:
        if f.format not in ('WAV','WAVEX') or f.samplerate != SR or f.channels != 1:
            raise ValueError('需要44100 Hz单声道WAV。')
        if not 0 < len(f) <= MAX_SECONDS*SR:
            raise ValueError('音频时长须在0至60秒之间。')
        x = f.read(dtype='float64')
    if not np.all(np.isfinite(x)):
        raise ValueError('音频含非有限值。')
    with TemporaryDirectory() as d:
        p = Path(d)/'metadata.npz'
        p.write_bytes(aux)
        m = load_metadata(p)
    k,n = m['k'],m['n']
    shape = tuple(m['watermark_shape'])
    if (k,n) not in ((2,4),(4,8)) or shape not in ((64,64),(128,128),(256,256)):
        raise ValueError('不支持的门限或水印尺寸。')
    if len(x) != m['audio_length'] or len(m['segments']) != n:
        raise ValueError('音频长度或份额数量与NPZ不匹配。')
    rows = int(np.sqrt(shape[0]*shape[1]//2))
    cols = (shape[0]*shape[1]//2 + rows-1)//rows
    prev = 0
    for s in m['segments']:
        w = s['watermark']
        if not (s['start']==prev and s['start']<s['end']<=len(x) and 4*rows*rows<=s['used_length']<=s['end']-s['start'] and s['used_length']%(4*rows)==0 and s['rows']==rows):
            raise ValueError('NPZ分段参数不合法。')
        prev=s['end']
        if s['wavelet']!='haar' or tuple(w['shape'])!=shape or w['length']!=shape[0]*shape[1]//2:
            raise ValueError('NPZ水印变换参数不匹配。')
        if not np.isfinite([s['alpha'],s['audio_mean'],s['s_max']]).all() or s['alpha']<=0 or s['s_max']<=0:
            raise ValueError('NPZ奇异值参数不合法。')
        for name, expected in [('U',(rows,rows)),('Vt',(rows,cols)),('a1',(shape[0]*shape[1]//2,))]:
            a=w[name]
            if a.shape!=expected or not np.isfinite(a).all():
                raise ValueError('NPZ矩阵尺寸或数值不合法。')
    if prev!=len(x):
        raise ValueError('NPZ分段未覆盖整个音频。')
    return x,m

def png_bytes(im):
    b=BytesIO(); Image.fromarray(im.astype(np.uint8)).save(b,format='PNG'); return b.getvalue()

def render_extraction():
    st.title('独立水印提取')
    st.caption('原始SS-TD · 非盲提取 · 需要配对辅助参数')
    mode=st.radio('文件来源',['上传WAV与NPZ','最近一次嵌入结果'],key='ext_mode')
    if mode=='上传WAV与NPZ':
        l,r=st.columns(2)
        a=l.file_uploader('带水印WAV',type=['wav'],key='ext_wav')
        b=r.file_uploader('NPZ辅助参数',type=['npz'],key='ext_npz')
        if a is None or b is None: return
        wav,aux=a.getvalue(),b.getvalue()
    else:
        r=st.session_state.get('embedding_result')
        if r is None:
            st.info('当前会话没有嵌入结果，请先嵌入或上传文件。'); return
        wav,aux=r['wav'],r['metadata_bytes']
    try:
        x,m=read_pair(wav,aux)
    except Exception as e:
        st.error(f'文件检查失败：{e}'); return
    k,n=m['k'],m['n']; shape=tuple(m['watermark_shape'])
    fingerprint=sha256(wav+aux).hexdigest()
    st.write(f'音频：{len(x)/SR:.2f} 秒；水印：{shape[0]} × {shape[1]}；Alpha：{m["alpha"]}；门限：({k},{n})')
    selected=st.multiselect('选择参与恢复的秘密份额',list(range(1,n+1)),default=list(range(1,k+1)),key='ext_shares_'+fingerprint)
    if len(selected)<k: st.warning(f'至少需要{k}张份额，目前选择{len(selected)}张。')
    st.caption('满足门限不保证攻击后恢复正确；本功能不进行纠错或主动同步。')
    st.audio(wav,format='audio/wav')
    signature=(fingerprint,tuple(selected))
    if st.button('执行独立水印提取',type='primary',disabled=len(selected)<k):
        st.session_state.pop('extraction_result',None)
        try:
            with st.spinner('正在提取秘密份额并恢复水印…'):
                recovered,details=extract_watermark(x,m,selected_indices=selected,return_details=True)
            st.session_state['extraction_result']=(signature,recovered,details)
        except Exception as e: st.error(f'提取失败：{e}')
    result=st.session_state.get('extraction_result')
    if result is None or result[0]!=signature: return
    _,recovered,details=result
    st.subheader('提取结果')
    st.image(recovered,caption='恢复水印',width=240)
    st.write('参与恢复的份额：'+', '.join(map(str,selected)))
    invalid=details['invalid_pixel_count']
    st.metric('恢复加密像素中的非法值256数量',invalid)
    if invalid: st.warning('存在非法有限域恢复值；原算法将其映射为0后解密。')
    st.info('已生成恢复图像，但未与原始水印比较时不能确认正确性或水印存在性。')
    with st.expander('查看参与恢复的秘密份额',expanded=True):
        columns=st.columns(min(len(selected),4))
        for i,(idx,share) in enumerate(zip(selected,details['recovered_shares'])):
            # Only display scaling, never cast the finite-field data directly to uint8.
            preview=np.rint(share.astype(float)*255/256).astype(np.uint8)
            columns[i%len(columns)].image(preview,caption=f'Share {idx}（显示映射）',width=150)
    st.download_button('下载恢复水印PNG',png_bytes(recovered),'recovered_watermark.png','image/png')
    st.subheader('可选：原始水印对照验证')
    ref=st.file_uploader('上传实际嵌入的原始灰度水印',type=['png','jpg','jpeg','bmp'],key='ext_reference')
    if ref is None: return
    try:
        with Image.open(BytesIO(ref.getvalue())) as im:
            if im.size!=(shape[1],shape[0]): raise ValueError('参考图尺寸必须与实际嵌入水印一致，不自动缩放。')
            original=np.asarray(im.convert('L'),dtype=np.uint8)
        l,r=st.columns(2)
        l.image(original,caption='参考水印',width=200); r.image(recovered,caption='恢复水印',width=200)
        vals=[ber(original,recovered),nc(original,recovered),psnr(original,recovered),pixel_accuracy(original,recovered)]
        for col,label,v in zip(st.columns(4),['BER','NC','PSNR','像素准确率'],vals):
            col.metric(label,'∞ dB' if np.isposinf(v) else ('未定义' if np.isnan(v) else (f'{v:.2%}' if label=='像素准确率' else f'{v:.6f}'+(' dB' if label=='PSNR' else ''))))
        if np.array_equal(original,recovered): st.success('参考水印验证：像素完全一致。')
        else: st.warning('参考水印验证：存在像素差异。')
    except Exception as e: st.error(f'参考水印检查失败：{e}')
