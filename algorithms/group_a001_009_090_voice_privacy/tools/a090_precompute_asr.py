"""阶段 1：只用 Whisper 把所有数据集的转写算完（独立进程，避免与 Toucan 同时占内存）。

输出到 config 的 `modules.asr.results_path/<dataset_name>/{text,utt2spk}`，
之后阶段 2 的 pipeline 会直接读这些文本（`force_compute_recognition: false`）。

用法：
    /opt/e2e-a090-venv/bin/python tools/a090_precompute_asr.py --config anon/anon_ims_sttts_vpc.yaml
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = "/opt/e2e-repro"
REPO = os.path.join(ROOT, "third_party", "speaker-anonymization")
sys.path.insert(0, ROOT)
sys.path.insert(0, REPO)
os.chdir(REPO)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("A090_KEEP_ASR", "1")
os.environ.setdefault("A090_NONEMPTY_TEXT", "1")

import tools.a090_asr_shim as shim  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="anon/anon_ims_sttts_vpc.yaml")
    args = ap.parse_args()

    from anonymization.modules.text.speech_recognition import ASRDataset
    from utils import get_datasets, parse_yaml
    from utils.data_io import read_kaldi_format

    cfg_p = Path(args.config)
    if not cfg_p.is_absolute():
        cfg_p = Path("configs", args.config)
    config = parse_yaml(cfg_p)
    datasets = get_datasets(config)
    asr_cfg = config["modules"]["asr"]
    out_root = asr_cfg["results_path"]

    import torch

    asr_lang = asr_cfg["lang"] if "lang" in asr_cfg else config.get("lang")
    asr_dev = os.environ.get("A090_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
    asr = shim.OpenAIWhisperASR(model_path=asr_cfg["model_path"], device=asr_dev,
                                lang=asr_lang, utt_start_token=asr_cfg.get("utt_start_token", ""),
                                utt_end_token=asr_cfg.get("utt_end_token", ""),
                                languages=asr_cfg.get("languages"),
                                fallback_lang=asr_cfg.get("fallback_lang"))
    for name, path in datasets.items():
        utt2spk = read_kaldi_format(path / "utt2spk")
        wav_scp = read_kaldi_format(path / "wav.scp")
        out = Path(out_root) / name
        if (out / "text").is_file() and len(read_kaldi_format(out / "text")) >= len(wav_scp):
            print(f"[asr] {name}: already done ({len(wav_scp)} utts) -> {out}", flush=True)
            continue
        ds = ASRDataset(utt2spk=utt2spk, wav_scp=wav_scp, already_recognized_utts=[],
                        utterance_list=None, n=None)
        asr.recognize_speech_of_dataset(ds, out_dir=out, save_intermediate=True)
        print(f"[asr] {name}: {len(ds)} utts -> {out}", flush=True)
    print("ASR precompute done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
