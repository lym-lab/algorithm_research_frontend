# -*- coding: utf-8 -*-
"""T8（HLTCOE / JHU，VPC 2024）本地推理引擎（自包含，所有资源都在本目录下）。

支持 6 条推理链路（frontend 的 system 参数）：
  admix        T8-5 Random Admixture p=0.4（默认；按 seed 以 40% 走 Whisper-VITS，60% 走 kNN-VC）
  knn          T8-2 kNN-VC（WavLM-Large 第 6 层逐帧 kNN，k=4，245 人 LibriTTS 目标池）
  tts          T8-1 Whisper-VITS（faster-whisper medium.en -> Piper LibriTTS 904 音色）
  conv_base    WavLMConv base（自训，WER 3.285%）
  conv_adv     WavLMConv + Adv（自训，WER 3.650%）
  conv_adv_disc WavLMConv + Adv + Discrete（自训，WER 4.015%）

说明：T8 论文里目标说话人/分支是按每句 utt id 的 md5 随机抽的；这里上传文件没有 utt id，
用 seed 代替（同一音频 + 同一 seed 结果可复现）。kNN/conv 目标池为 LibriTTS 245 人（论文为 VoxCeleb）。
"""
import os, sys, re, json, math, time, threading, tempfile
import numpy as np
import torch
import torch.nn.functional as F
import soundfile as sf
import torchaudio
from scipy.signal import resample_poly

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, "models")
KNN_DIR = os.path.join(HERE, "third_party", "knn-vc")
WAVLM_HF = os.path.join(MODELS, "wavlm-large-hf")
PREMATCH = os.path.join(MODELS, "prematch_g_02500000.pt")
REF_DIR = os.path.join(MODELS, "ref_feats")
REFS_JSON = os.path.join(MODELS, "knn_refs.json")
CONV_DIR = os.path.join(MODELS, "conv")
PIPER_ONNX = os.path.join(MODELS, "piper_libritts", "en_US-libritts_r-medium.onnx")
PIPER_CFG = PIPER_ONNX + ".json"
WHISPER_DIR = os.path.join(MODELS, "faster-whisper-medium.en")

if KNN_DIR not in sys.path:
    sys.path.insert(0, KNN_DIR)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

SYSTEMS = {
    "admix": "T8-5 Admixture p=0.4（kNN-VC + Whisper-VITS 随机混合）",
    "knn": "T8-2 kNN-VC",
    "tts": "T8-1 Whisper-VITS",
    "conv_base": "WavLMConv base（自训 ID5）",
    "conv_adv": "WavLMConv + Adv（自训 ID6）",
    "conv_adv_disc": "WavLMConv + Adv + Discrete（自训 ID8）",
}

_LOCK = threading.Lock()
_STATE = {"eng": None}


def _map_key(k):
    """HF microsoft/wavlm-large 权重名 -> kNN-VC 仓库 WavLM 实现权重名（与复现时逐层校验过 cos=1.0）。"""
    if k == "masked_spec_embed":
        return "mask_emb"
    if k.startswith("feature_projection.layer_norm."):
        return k.replace("feature_projection.layer_norm.", "layer_norm.", 1)
    if k.startswith("feature_projection.projection."):
        return k.replace("feature_projection.projection.", "post_extract_proj.", 1)
    if k.startswith("feature_extractor.conv_layers."):
        m = re.match(r"feature_extractor\.conv_layers\.(\d+)\.(conv|layer_norm)\.(weight|bias)", k)
        if m:
            i, kind, p = m.groups()
            return ("feature_extractor.conv_layers.%s.0.weight" % i) if kind == "conv" else ("feature_extractor.conv_layers.%s.2.1.%s" % (i, p))
    if k.startswith("encoder.pos_conv_embed.conv."):
        return k.replace("encoder.pos_conv_embed.conv.", "encoder.pos_conv.0.", 1)
    m = re.match(r"encoder\.layers\.(\d+)\.(.+)", k)
    if m:
        i, rest = m.groups()
        pre = "encoder.layers.%s." % i
        if rest.startswith("attention."):
            r = rest[len("attention."):]
            if r == "gru_rel_pos_const":
                return pre + "self_attn.grep_a"
            if r.startswith("gru_rel_pos_linear."):
                return pre + "self_attn.grep_linear." + r[len("gru_rel_pos_linear."):]
            if r.startswith("rel_attn_embed."):
                return pre + "self_attn.relative_attention_bias." + r[len("rel_attn_embed."):]
            return pre + "self_attn." + r
        if rest.startswith("layer_norm."):
            return pre + "self_attn_layer_norm." + rest[len("layer_norm."):]
        if rest.startswith("feed_forward.intermediate_dense."):
            return pre + "fc1." + rest[len("feed_forward.intermediate_dense."):]
        if rest.startswith("feed_forward.output_dense."):
            return pre + "fc2." + rest[len("feed_forward.output_dense."):]
        return pre + rest
    return k


def _load_wavlm(device):
    from wavlm.WavLM import WavLM, WavLMConfig
    sd = torch.load(os.path.join(WAVLM_HF, "pytorch_model.bin"), map_location="cpu", weights_only=False)
    sd = {_map_key(k): v for k, v in sd.items()}
    cfg = WavLMConfig(dict(
        extractor_mode="layer_norm", encoder_layers=24, encoder_embed_dim=1024, encoder_ffn_embed_dim=4096,
        encoder_attention_heads=16, layer_norm_first=True, relative_position_embedding=True,
        num_buckets=320, max_distance=800, gru_rel_pos=True, conv_pos=128, conv_pos_groups=16,
        normalize=False, dropout=0.0, attention_dropout=0.0, activation_dropout=0.0, layerdrop=0.0))
    m = WavLM(cfg)
    miss, unexp = m.load_state_dict(sd, strict=False)
    assert len(miss) == 0 and len(unexp) == 0, (miss[:3], unexp[:3])
    return m.to(device).eval()


def _load_knn(device):
    from hifigan.models import Generator
    from hifigan.utils import AttrDict
    from matcher import KNeighborsVC
    with open(os.path.join(KNN_DIR, "hifigan", "config_v1_wavlm.json")) as f:
        h = AttrDict(json.loads(f.read()))
    gen = Generator(h).to(device)
    state = torch.load(PREMATCH, map_location=device, weights_only=False)
    gen.load_state_dict(state["generator"])
    gen.eval()
    gen.remove_weight_norm()
    wavlm = _load_wavlm(device)
    return KNeighborsVC(wavlm, gen, h, device)


def _load_conv(device, knn, system):
    from conv_model import WavLMConv
    path = os.path.join(CONV_DIR, "%s.pt" % system)
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = ck.get("cfg", {})
    model = WavLMConv(feat_dim=cfg.get("feat_dim", 1024), d_model=cfg.get("d_model", 512),
                      enc_layers=cfg.get("enc_layers", 4), dec_layers=cfg.get("dec_layers", 6),
                      nhead=cfg.get("nhead", 8), dim_ff=cfg.get("dim_ff", 1024),
                      dropout=0.0, n_clusters=cfg.get("n_clusters") or 0,
                      ctc_scale=cfg.get("ctc_scale", 10.0)).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model


def get_engine():
    """懒加载：首次调用才把 WavLM / HiFi-GAN / 参考池列表准备好。"""
    with _LOCK:
        if _STATE["eng"] is not None:
            return _STATE["eng"]
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        t0 = time.time()
        knn = _load_knn(dev)
        refs = json.load(open(REFS_JSON, encoding="utf-8"))
        durs = {int(k): sum(r["dur"] for r in v) for k, v in refs.items()}
        valid = [i for i in range(247) if durs.get(i, 0) >= 2.5]
        eng = {"dev": dev, "knn": knn, "valid": valid, "conv": {}, "ref_cache": {},
               "whisper": None, "piper": None}
        _STATE["eng"] = eng
        print("[t8] 引擎就绪 device=%s，kNN 目标池 %d 人，加载 %.0fs" % (dev, len(valid), time.time() - t0), flush=True)
        return eng


def _load_whisper(eng):
    if eng["whisper"] is None:
        os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
        if os.name == "nt":
            try:
                win_bin = r"D:/anaconda/envs/py10/bin"
                if os.path.isdir(win_bin):
                    os.environ["PATH"] = win_bin + os.pathsep + os.environ.get("PATH", "")
                    os.add_dll_directory(win_bin)
            except Exception:
                pass
        from faster_whisper import WhisperModel
        eng["whisper"] = WhisperModel(WHISPER_DIR, device=eng["dev"], compute_type="float16" if eng["dev"] == "cuda" else "int8")
    return eng["whisper"]


def _load_piper(eng):
    if eng["piper"] is None:
        from piper import PiperVoice
        eng["piper"] = PiperVoice.load(PIPER_ONNX, config_path=PIPER_CFG)
    return eng["piper"]


def _to_tensor16k(w):
    return torch.from_numpy(np.asarray(w, dtype=np.float32))[None]


def _vocode(eng, feats_1t):
    """feats_1t: (1,T,1024) WavLM 第 6 层特征 -> 16 kHz 波形（-16 dB 响度归一化）。"""
    knn = eng["knn"]
    with torch.no_grad():
        y = knn.vocode(feats_1t.to(eng["dev"]).float()).cpu().squeeze()
    if y.dim() == 0:
        y = y[None]
    loud = torchaudio.functional.loudness(y[None], 16000)
    y = torchaudio.functional.gain(y, -16 - loud).clamp(-1, 1)
    return y.numpy().astype(np.float32)


def _run_knn(eng, w, seed, topk=4):
    valid = eng["valid"]
    rng = np.random.default_rng(int(seed))
    ti = int(valid[int(rng.integers(0, len(valid)))])
    if ti not in eng["ref_cache"]:
        eng["ref_cache"][ti] = torch.load(os.path.join(REF_DIR, "%d.pt" % ti), map_location="cpu",
                                          weights_only=True).float()
    mset = eng["ref_cache"][ti].to(eng["dev"])
    from matcher import fast_cosine_dist
    knn = eng["knn"]
    with torch.no_grad():
        f = knn.wavlm.extract_features(_to_tensor16k(w).to(eng["dev"]), output_layer=6,
                                       ret_layer_results=False)[0][0]
        d = fast_cosine_dist(f, mset, device=eng["dev"])
        pred = mset[d.topk(k=topk, largest=False, dim=-1).indices].mean(dim=1)
        y = knn.vocode(pred.unsqueeze(0)).cpu().squeeze()
    if y.dim() == 0:
        y = y[None]
    loud = torchaudio.functional.loudness(y[None], 16000)
    y = torchaudio.functional.gain(y, -16 - loud).clamp(-1, 1)
    return y.numpy().astype(np.float32), {"target_pool_index": ti, "knn_k": topk}


def _run_tts(eng, w, seed, tmp_dir):
    text = ""
    model = _load_whisper(eng)
    tf = tempfile.NamedTemporaryFile(suffix=".wav", delete=False, dir=tmp_dir)
    try:
        sf.write(tf.name, w, 16000, subtype="PCM_16")
        tf.close()
        segs, _ = model.transcribe(tf.name, language="en", beam_size=1, vad_filter=False,
                                   condition_on_previous_text=False)
        text = "".join(s.text for s in segs).strip()
    finally:
        try:
            os.unlink(tf.name)
        except OSError:
            pass
    if not text:
        raise ValueError("Whisper 没有转写出文本，请换一段更清晰的语音")
    rng = np.random.default_rng(int(seed))
    spk = int(rng.integers(0, 904))
    voice = _load_piper(eng)
    from piper import SynthesisConfig
    chunks = list(voice.synthesize(text, syn_config=SynthesisConfig(speaker_id=spk)))
    if not chunks:
        raise ValueError("Piper VITS 合成失败")
    a = np.concatenate([c.audio_float_array for c in chunks]).astype(np.float32)
    sr = int(chunks[0].sample_rate)
    if sr != 16000:
        a = resample_poly(a, 16000, sr).astype(np.float32)
    return a.astype(np.float32), {"text": text, "vits_voice": spk, "n_voices": 904}


def _run_conv(eng, w, system):
    knn = eng["knn"]
    if system not in eng["conv"]:
        eng["conv"][system] = _load_conv(eng["dev"], knn, system)
    model = eng["conv"][system]
    with torch.no_grad():
        f = knn.wavlm.extract_features(_to_tensor16k(w).to(eng["dev"]), output_layer=6,
                                       ret_layer_results=False)[0][0]
        pred, _ = model(f[None].to(eng["dev"]))
        y = knn.vocode(pred.to(eng["dev"])).cpu().squeeze()
    if y.dim() == 0:
        y = y[None]
    loud = torchaudio.functional.loudness(y[None], 16000)
    y = torchaudio.functional.gain(y, -16 - loud).clamp(-1, 1)
    return y.numpy().astype(np.float32), {"conv_ckpt": "%s.pt" % system}


def anonymize(w, system="admix", seed=42, tmp_dir=None):
    """w: 16 kHz float32 单声道波形 -> (匿名 wav, 报告 dict)。"""
    if system not in SYSTEMS:
        raise ValueError("未知 system：%s（可选：%s）" % (system, ", ".join(SYSTEMS)))
    eng = get_engine()
    seed = int(seed)
    if tmp_dir is None:
        tmp_dir = HERE
    if system == "admix":
        rng = np.random.default_rng(seed)
        use_tts = bool(rng.random() < 0.4)
        if use_tts:
            y, info = _run_tts(eng, w, seed, tmp_dir)
            branch = "Whisper-VITS（T8-1）"
        else:
            y, info = _run_knn(eng, w, seed)
            branch = "kNN-VC（T8-2）"
        report = {"system": "admix", "system_label": SYSTEMS["admix"], "branch": branch, "seed": seed, **info}
    elif system == "knn":
        y, info = _run_knn(eng, w, seed)
        report = {"system": "knn", "system_label": SYSTEMS["knn"], "seed": seed, **info}
    elif system == "tts":
        y, info = _run_tts(eng, w, seed, tmp_dir)
        report = {"system": "tts", "system_label": SYSTEMS["tts"], "seed": seed, **info}
    else:
        y, info = _run_conv(eng, w, system)
        report = {"system": system, "system_label": SYSTEMS[system], "seed": seed, **info}
    return y, report
