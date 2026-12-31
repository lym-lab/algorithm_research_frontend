"""Metrics with explicit signal, bit and aggregation conventions."""
import numpy as np
from scipy.signal import stft
from scipy.stats import t as student_t, ttest_rel

def bit_metrics(reference,predicted):
    a=np.asarray(reference);b=np.asarray(predicted)
    if a.shape!=b.shape or not a.size or not np.all((a==0)|(a==1)) or not np.all((b==0)|(b==1)):
        raise ValueError("Aligned nonempty binary arrays required")
    a=a.reshape(-1);b=b.reshape(-1)
    tp=int(np.sum((a==1)&(b==1)));tn=int(np.sum((a==0)&(b==0)))
    fp=int(np.sum((a==0)&(b==1)));fn=int(np.sum((a==1)&(b==0)))
    def ratio(n,d):return float(n/d) if d else None
    p=ratio(tp,tp+fp);recall=ratio(tp,tp+fn);acc=(tp+tn)/len(a)
    denominator=np.sqrt(float(tp+fp)*float(tp+fn)*float(tn+fp)*float(tn+fn))
    expected=((tp+fp)*(tp+fn)+(tn+fn)*(tn+fp))/len(a)**2
    return {"bits":len(a),"ber":(fp+fn)/len(a),"accuracy":acc,
            "precision":p,"recall":recall,"sensitivity":recall,"specificity":ratio(tn,tn+fp),
            "f1":ratio(2*tp,2*tp+fp+fn),"fpr":ratio(fp,fp+tn),"fnr":ratio(fn,fn+tp),
            "mcc":ratio(tp*tn-fp*fn,denominator),"cohen_kappa":ratio(acc-expected,1-expected),
            "tp":tp,"tn":tn,"fp":fp,"fn":fn,"undefined_denominators":"null, not zero"}

def signal_metrics(reference,processed,sample_rate=16000,peak=1.,n_fft=512):
    x=np.asarray(reference,dtype=np.float64);y=np.asarray(processed,dtype=np.float64)
    if x.ndim!=1 or x.shape!=y.shape or len(x)<n_fft or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Aligned finite mono signals of >=n_fft samples required; no automatic alignment")
    if peak<=0 or sample_rate<=0:raise ValueError("Invalid peak/sample rate")
    mse=float(np.mean((x-y)**2));energy=float(np.mean(x*x))
    norm=np.linalg.norm(x)*np.linalg.norm(y)
    _,_,sx=stft(x,fs=sample_rate,nperseg=n_fft,noverlap=n_fft//2,boundary=None,padded=False)
    _,_,sy=stft(y,fs=sample_rate,nperseg=n_fft,noverlap=n_fft//2,boundary=None,padded=False)
    logdiff=20*np.log10(np.maximum(np.abs(sx),1e-8))-20*np.log10(np.maximum(np.abs(sy),1e-8))
    def db(num,den):return float(10*np.log10(num/den)) if den>0 and num>0 else ("inf" if den==0 and num>0 else None)
    return {"mse":mse,"snr_db":db(energy,mse),"psnr_db":db(peak**2,mse),
            "normalized_audio_correlation":float(x@y/norm) if norm else None,
            "lsd_db":float(np.mean(np.sqrt(np.mean(logdiff**2,axis=0)))),
            "lsd_definition":"mean framewise RMS of 20log10 magnitude spectra; epsilon1e-8",
            "peak":peak}

def pesq_score(reference,processed,sample_rate=16000,mode="wb"):
    if (mode=="wb" and sample_rate!=16000) or (mode=="nb" and sample_rate not in (8000,16000)):
        raise ValueError("Unsupported PESQ mode/sample rate")
    if mode not in ("wb","nb"):raise ValueError("Specify wb or nb")
    if np.shape(reference)!=np.shape(processed):raise ValueError("Unaligned PESQ pair")
    try:from pesq import pesq
    except ImportError as e:raise RuntimeError("Optional pesq package is absent; PESQ is unavailable, never replaced by a proxy") from e
    return float(pesq(sample_rate,np.asarray(reference),np.asarray(processed),mode))

def repeated_summary(values,confidence=0.95):
    x=np.asarray(values,dtype=float)
    if x.ndim!=1 or len(x)<2 or not np.isfinite(x).all() or not 0<confidence<1:
        raise ValueError("At least two finite independent-run values required")
    mean=float(x.mean());std=float(x.std(ddof=1));half=float(student_t.ppf((1+confidence)/2,len(x)-1)*std/np.sqrt(len(x)))
    return {"n":len(x),"mean":mean,"std_sample":std,"confidence":confidence,"ci":[mean-half,mean+half]}

def paired_comparison(first,second):
    a=np.asarray(first,dtype=float);b=np.asarray(second,dtype=float)
    if a.shape!=b.shape or a.ndim!=1 or len(a)<2 or not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError("Matched finite runs required")
    delta=a-b
    if np.std(delta)==0:
        return {"mean_difference":float(delta.mean()),"pvalue":1. if np.all(delta==0) else None,"note":"degenerate constant paired differences"}
    statistic,p=ttest_rel(a,b)
    return {"mean_difference":float(delta.mean()),"t_statistic":float(statistic),"pvalue":float(p),"test":"two-sided paired t, independent matched runs"}

