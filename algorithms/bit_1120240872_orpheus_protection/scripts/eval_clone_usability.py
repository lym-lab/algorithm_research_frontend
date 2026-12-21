"""克隆可用性评测:伪造品是否仍然"可用"。

音色相似度(SIS)无法区分"克隆了这首歌"与"从垃圾合成的目标音色音频"。
防御的真实目标是让伪造品失去可用性——即旋律与歌词被摧毁。
指标(对 clone_raw 与 clone_adv 分别测,对比其相对原始人声的偏离):
  - F0_melody_dev:克隆 F0 轨道 vs 原始人声 F0 轨道的中位偏差(音分,crepe)
  - CER:克隆转写 vs 原始人声转写的字错误率(whisper-small)
判定方向:clone_adv 的两项显著大于 clone_raw → 伪造品不可用 → 防御有效。
用法:python scripts/eval_clone_usability.py --tag e_full_umx
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, ".")
import torch  # noqa: E402
import torchaudio.functional as AF  # noqa: E402

from src.encoders.crepe_enc import CrepeF0AttackHead  # noqa: E402
from scripts.run_protected_eval import ROOT, SR  # noqa: E402


def load16(p: Path) -> torch.Tensor:
    import soundfile as sf
    w, s = sf.read(p, dtype="float32")
    if w.ndim > 1:
        w = w.mean(axis=1)
    t = torch.from_numpy(w).unsqueeze(0)
    return AF.resample(t, s, 16000) if s != 16000 else t


def f0_track(head, wav16):
    c, per = head.f0_cents(wav16.cuda(), 16000)
    return c.squeeze(0).cpu(), per.squeeze(0).cpu()


def melody_dev(head, clone_p: Path, truth16: torch.Tensor):
    c_t, p_t = f0_track(head, truth16)
    c_c, p_c = f0_track(head, load16(clone_p))
    n = min(len(c_t), len(c_c))
    m = (p_t[:n] > 0.4) & (p_c[:n] > 0.4)
    if int(m.sum()) < 5:
        return None
    return (c_c[:n][m] - c_t[:n][m]).abs().median().item()


_asr = None


def transcribe(wav16: torch.Tensor) -> str:
    global _asr
    if _asr is None:
        import os
        os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        proc = WhisperProcessor.from_pretrained("openai/whisper-small")
        model = WhisperForConditionalGeneration.from_pretrained(
            "openai/whisper-small").cuda().eval()
        _asr = (proc, model)
    proc, model = _asr
    inp = proc(wav16.squeeze(0).numpy(), sampling_rate=16000,
               return_tensors="pt").input_features.cuda()
    with torch.no_grad():
        ids = model.generate(inp, language="en")
    return proc.batch_decode(ids, skip_special_tokens=True)[0].strip()


def cer(a: str, b: str) -> float:
    """字符错误率(a 为参考)。"""
    a, b = a.lower(), b.lower()
    if not a:
        return 0.0 if not b else 1.0
    import difflib
    return 1 - difflib.SequenceMatcher(None, a, b).ratio()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    exp = ROOT / "experiments/main" / args.tag
    res = json.loads((exp / "result.json").read_text())
    truth = ROOT / "experiments/baseline/clips" / res["clip"].replace("_mix.wav", "_voc.wav")

    head = CrepeF0AttackHead(device="cuda")
    truth16 = load16(truth)

    out = {"tag": args.tag}
    for name in ("chain_raw", "chain_adv"):
        conv = sorted((exp / name / "converted").glob("*.wav"))
        if not conv:
            out[name] = None
            continue
        clone_p = conv[0]
        c16 = load16(clone_p)
        dev = melody_dev(head, clone_p, truth16)
        out[name] = {
            "F0_melody_dev_cents": round(dev, 1) if dev is not None else None,
            "voiced_frames_note": "有声帧不足(克隆输出近非语音)" if dev is None else "",
            "transcript": transcribe(c16)[:80],
        }
    out["truth_transcript"] = transcribe(truth16)[:80]
    out["CER_raw_vs_truth"] = round(cer(out["truth_transcript"], out["chain_raw"]["transcript"]), 3)
    out["CER_adv_vs_truth"] = round(cer(out["truth_transcript"], out["chain_adv"]["transcript"]), 3)
    (exp / "usability.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
