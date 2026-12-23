"""R12-B: Streamlit embedding page; does not change src algorithms."""
from pathlib import Path
from io import BytesIO
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
import soundfile as sf
import streamlit as st
import matplotlib.pyplot as plt
from PIL import Image
from src.embedding import embed_watermark
from src.extraction import extract_watermark
from src.metadata import save_metadata, load_metadata
from src.metrics import evaluate

ROOT = Path(__file__).resolve().parent
SR = 44100
MAX_SECONDS = 60

def wav_bytes(audio, sr, subtype):
    b = BytesIO()
    sf.write(b, audio, sr, format='WAV', subtype=subtype)
    return b.getvalue()

def read_audio(source):
    with sf.SoundFile(source) as f:
        if f.samplerate != SR or f.channels != 1:
            raise ValueError('请使用44100 Hz单声道WAV；本阶段不自动重采样或混音。')
        if not 0 < len(f) <= MAX_SECONDS * SR:
            raise ValueError('音频长度必须大于0且不超过60秒。')
        x = f.read(dtype='float64')
    if not np.all(np.isfinite(x)) or not np.any(x):
        raise ValueError('音频为空、静音或包含非有限值。')
    if np.max(np.abs(x)) > 1:
        raise ValueError('输入音频幅值超出[-1,1]。')
    return x

def run_embedding(x, wm, alpha, k, n, key1, key2, subtype):
    y, meta = embed_watermark(x, wm, alpha=alpha, k=k, n=n,
                              key1=key1, key2=key2, seed=42)
    if not np.all(np.isfinite(y)):
        raise ValueError('嵌入结果包含非有限值。')
    clip = int(np.count_nonzero((y < -1) | (y > 32767/32768)))
    blob = wav_bytes(y, SR, subtype)
    received, sr = sf.read(BytesIO(blob), dtype='float64')
    with TemporaryDirectory() as d:
        p = Path(d) / 'metadata.npz'
        save_metadata(p, meta)
        aux = p.read_bytes()
        recovered = extract_watermark(received, load_metadata(p), selected_indices=list(range(1,k+1)))
    scores = evaluate(x, received, wm, recovered, sr)
    return dict(original=x, marked=received, watermark=wm, recovered=recovered,
                wav=blob, metadata_bytes=aux, sr=sr, metrics=scores,
                alpha=alpha, k=k, n=n, subtype=subtype, clip=clip,
                exact=bool(np.array_equal(wm,recovered)),
                reference_rms=float(np.sqrt(np.mean(received**2))))

def plot_result(r):
    x,y,sr = r['original'],r['marked'],r['sr']
    # Display min/max envelopes to retain transient peaks.
    step = max(1, len(x)//3000)
    starts = np.arange(0,len(x),step)
    t = starts/sr
    fig, axes = plt.subplots(2,1,figsize=(10,4),sharex=True)
    for ax, a, label in zip(axes,[x,y],['Original','Watermarked']):
        ax.fill_between(t,np.minimum.reduceat(a,starts),np.maximum.reduceat(a,starts),alpha=.7)
        ax.set_ylabel(label); ax.grid(alpha=.2)
    axes[-1].set_xlabel('Time (s)'); fig.tight_layout(); st.pyplot(fig); plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,3))
    for a,label in [(x,'Original'),(y,'Watermarked'),(y-x,'Difference')]:
        mag=np.abs(np.fft.rfft(a))/len(a)
        ax.plot(np.fft.rfftfreq(len(a),1/sr),20*np.log10(np.maximum(mag,1e-12)),label=label,linewidth=.7)
    ax.set_xlabel('Frequency (Hz)'); ax.set_ylabel('Magnitude (dB)'); ax.legend(); fig.tight_layout(); st.pyplot(fig); plt.close(fig)

def render_embedding():
    st.title('音频水印嵌入')
    st.caption('原始SS-TD算法 · 固定实验种子42 · 默认高保真配置')
    left,right=st.columns(2)
    with left:
        mode=st.radio('音频来源',['项目示例','上传WAV'],key='emb_audio_mode')
        if mode=='项目示例':
            paths=sorted((ROOT/'data/audio/sqam_processed/10s_raw').glob('*.wav'))
            source=st.selectbox('SQAM音频',paths,format_func=lambda p:p.name) if paths else None
            if not paths: st.warning('未找到示例音频，请选择上传WAV。')
        else:
            source=st.file_uploader('上传WAV',type=['wav'],key='emb_audio')
    with right:
        mode_w=st.radio('水印来源',['项目示例','上传图片'],key='emb_wm_mode')
        size=st.selectbox('水印尺寸',[64,128,256])
        if mode_w=='项目示例':
            paths=sorted((ROOT/'data/watermarks').glob(f'*_{size}.png'))
            names=[p.name for p in paths]
            default=f'cameraman_{size}.png'
            image_source=st.selectbox('标准水印',paths,index=names.index(default) if default in names else 0,format_func=lambda p:p.name) if paths else None
            if not paths: st.warning('未找到标准水印，请选择上传图片。')
        else:
            image_source=st.file_uploader('上传图片',type=['png','jpg','jpeg','bmp'],key='emb_image')
    a,b,c=st.columns(3)
    alpha=a.number_input('Alpha',min_value=.01,max_value=3.,value=.25,step=.05,format='%.4f')
    threshold=b.selectbox('秘密共享配置',[(2,4),(4,8)],format_func=lambda v:f'({v[0]}, {v[1]})')
    subtype=c.selectbox('输出格式',['PCM_16','FLOAT'])
    k,n=threshold
    with st.expander('实验密钥设置（非生产级安全）'):
        key1=int(st.number_input('GRP密钥',0,255,173))
        key2=int(st.number_input('XOR密钥',0,255,91))
        st.warning('辅助参数以明文保存密钥；固定种子仅用于实验复现。')
    rows=int(np.sqrt(size*size//2)); minimum=4*rows*rows*n
    st.caption(f'当前实现所需最少采样点：{minimum:,}，约 {minimum/SR:.2f} 秒。')
    try:
        x=read_audio(BytesIO(source.getvalue()) if hasattr(source,'getvalue') else source) if source is not None else None
        wm=None
        if image_source is not None:
            with Image.open(BytesIO(image_source.getvalue()) if hasattr(image_source,'getvalue') else image_source) as im:
                if im.width*im.height>16000000: raise ValueError('图片过大，请使用较小图片。')
                wm=np.asarray(im.convert('L').resize((size,size),Image.Resampling.LANCZOS),dtype=np.uint8)
            st.image(wm,caption='实际嵌入的灰度水印',width=160)
        if x is not None: st.caption(f'音频：{len(x)/SR:.2f} 秒，{len(x):,} 采样点。')
        valid=x is not None and wm is not None and len(x)>=minimum
        if x is not None and len(x)<minimum: st.error('载体长度不足，请更换音频或减少水印尺寸/份额数量。')
    except Exception as e:
        st.error(str(e)); valid=False
    if st.button('执行水印嵌入与闭环验证',type='primary',disabled=not valid):
        st.session_state.pop('embedding_result',None)
        try:
            with st.spinner('正在嵌入、保存WAV及辅助参数并重新提取水印…'):
                st.session_state['embedding_result']=run_embedding(x,wm,alpha,k,n,key1,key2,subtype)
        except Exception as e: st.exception(e)
    r=st.session_state.get('embedding_result')
    if r is None: return
    st.divider(); st.subheader('最近一次成功执行的结果')
    st.caption(f"Alpha={r['alpha']}, (k,n)=({r['k']},{r['n']}), {r['subtype']}；修改输入后需重新执行。")
    m=r['metrics']; cols=st.columns(4)
    for col,key in zip(cols,['SNR','BER','NC','PSNR']): col.metric(key,f'{m[key]:.4f}'+(' dB' if key in ('SNR','PSNR') else ''))
    if r['exact']: st.success('闭环验证：水印像素完全一致。')
    else: st.warning('闭环验证：存在恢复错误，请查看实际指标。')
    if r['clip']: st.warning(f"潜在PCM16削波采样点：{r['clip']}。FLOAT文件可保留超范围数值，但播放可能失真。")
    st.write(f"名义容量：{m['Capacity']:.2f} bps；辅助参数：{len(r['metadata_bytes']):,} bytes")
    l,h=st.columns(2)
    with l:
        st.image(r['watermark'],caption='原始水印',width=200)
        st.audio(wav_bytes(r['original'],SR,'PCM_16'),format='audio/wav')
        st.caption('原始音频')
    with h:
        st.image(r['recovered'],caption='闭环恢复水印',width=200)
        st.audio(r['wav'],format='audio/wav'); st.caption('带水印音频（FLOAT播放支持取决于浏览器）')
    st.dataframe(pd.DataFrame([m]),hide_index=True)
    plot_result(r)
    l,h=st.columns(2)
    l.download_button('下载带水印音频',r['wav'],'watermarked.wav','audio/wav')
    h.download_button('下载NPZ辅助参数',r['metadata_bytes'],'metadata.npz','application/octet-stream')
    st.caption('请将WAV与对应NPZ配对保存。RMS参考值目前仅保存在当前会话，不写入原始NPZ。')
