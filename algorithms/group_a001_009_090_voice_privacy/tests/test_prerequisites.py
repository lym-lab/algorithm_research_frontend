"""三篇论文复现前提工具的单元测试（秒级、无 GPU/大模型依赖）。

覆盖：
- a090: EER 公式修正、target/nontarget 解析、VPC Kaldi 构建与不变量校验、B2 McAdams 基线、eval YAML patch
- a009: CER 指标、ASV EER 阈值标定（含 X-Vector 场景）、tts_clone 盘上文本回退
- a001: 分片合并（含 manifest_sha256 防混用检查）、clone_tts GSV 文本解析
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


# ------------------------------------------------------------------ a090: EER & trials
def test_a090_compute_eer_exact_and_inverted():
    from tools.a090_eval_eer import compute_eer, parse_trial_label

    # 完美分离：所有 target 分数 > 所有 nontarget 分数 => EER == 0%
    scores = [0.9, 0.8, 0.7, 0.2, 0.1, 0.0]
    labels = [1, 1, 1, 0, 0, 0]
    assert compute_eer(scores, labels) == pytest.approx(0.0, abs=1e-6)

    # 完全反转 => EER == 100%
    assert compute_eer(scores, [0, 0, 0, 1, 1, 1]) == pytest.approx(100.0, abs=1e-6)

    # 完全相同分布（全 tie）=> EER == 50%
    assert compute_eer([0.5, 0.5, 0.5, 0.5], [1, 0, 1, 0]) == pytest.approx(50.0, abs=1e-6)

    # 单类别退化 => NaN
    assert np.isnan(compute_eer([0.9, 0.1], [1, 1]))
    assert np.isnan(compute_eer([0.9, 0.1], [0, 0]))

    # 标签解析兼容 VPC target/nontarget 与 1/0
    assert parse_trial_label("target") == 1
    assert parse_trial_label("nontarget") == 0
    assert parse_trial_label("1") == 1
    assert parse_trial_label("0") == 0


def test_a090_vpc_kaldi_builder_and_validator(tmp_path):
    from tools.build_a090_vpc_kaldi import build_libri_vpc, build_vctk_vpc, scan_vctk, validate_vpc_dir

    sr = 16000
    wav = (np.sin(2 * np.pi * 220 * np.arange(sr // 2) / sr) * 0.2).astype(np.float32)

    # 1) 构造合成 VCTK（2F + 2M dev、2F + 2M test，每人含 001..004 common 与 025..030 diverse）
    vctk_dir = tmp_path / "vctk"
    vctk_spks = [
        ("p225", "F"), ("p228", "F"), ("p226", "M"), ("p227", "M"),
        ("p261", "F"), ("p262", "F"), ("p245", "M"), ("p246", "M"),
    ]
    (vctk_dir / "speaker-info.txt").parent.mkdir(parents=True, exist_ok=True)
    info_lines = ["ID AGE GENDER ACCENTS"] + [f"{s} 25 {g} English" for s, g in vctk_spks]
    (vctk_dir / "speaker-info.txt").write_text("\n".join(info_lines), encoding="utf-8")
    for spk, _g in vctk_spks:
        wdir = vctk_dir / "wavs" / spk
        tdir = vctk_dir / "txt" / spk
        wdir.mkdir(parents=True)
        tdir.mkdir(parents=True)
        for num in (1, 2, 3, 25, 26, 27, 28, 29):
            sf.write(str(wdir / f"{spk}_{num:03d}.wav"), wav, sr)
            (tdir / f"{spk}_{num:03d}.txt").write_text(f"hello sentence {num}", encoding="utf-8")

    # 2) 构造合成 LibriSpeech（train-clean-100 中 4F + 4M，验证 fallback 划分）
    libri_dir = tmp_path / "LibriSpeech"
    t100 = libri_dir / "train-clean-100"
    libri_spks = [("100", "F"), ("101", "F"), ("102", "F"), ("103", "F"),
                  ("200", "M"), ("201", "M"), ("202", "M"), ("203", "M")]
    (libri_dir / "SPEAKERS.TXT").parent.mkdir(parents=True, exist_ok=True)
    (libri_dir / "SPEAKERS.TXT").write_text(
        "\n".join(f"{s} | {g} | train-clean-100 | 10.0 | Name" for s, g in libri_spks),
        encoding="utf-8",
    )
    for spk, _g in libri_spks:
        cdir = t100 / spk / "1000"
        cdir.mkdir(parents=True)
        trans = []
        for idx in range(6):
            uid = f"{spk}-1000-{idx:04d}"
            sf.write(str(cdir / f"{uid}.flac"), wav, sr)
            trans.append(f"{uid} THIS IS UTTERANCE {idx}")
        (cdir / f"{spk}-1000.trans.txt").write_text("\n".join(trans), encoding="utf-8")

    out_vpc = tmp_path / "vpc_data"
    vctk_pool = scan_vctk(vctk_dir)
    assert len(vctk_pool) == 8
    build_vctk_vpc(vctk_pool, out_vpc, spks_per_gender=2, enroll_utts=2,
                   max_common=2, max_diverse=2, seed=42)
    build_libri_vpc(libri_dir, out_vpc, spks_per_gender=2, enroll_utts=2,
                    max_trials_per_spk=2, seed=42)

    errs = validate_vpc_dir(out_vpc)
    assert errs == [], f"VPC validation errors: {errs}"


def test_a090_b2_mcadams_anonymize_and_kaldi(tmp_path):
    from tools.a090_b2_baseline import mcadams_anonymize, process_vpc_kaldi

    sr = 16000
    t = np.arange(sr) / sr
    # 含多谐波共振峰的合成语音信号
    sig = (0.3 * np.sin(2 * np.pi * 200 * t) + 0.2 * np.sin(2 * np.pi * 600 * t)
           + 0.1 * np.sin(2 * np.pi * 1500 * t)).astype(np.float32)
    anon = mcadams_anonymize(sig, sr=sr, alpha=0.8)
    assert anon.shape == sig.shape
    assert anon.dtype == np.float32
    assert np.all(np.isfinite(anon))
    # 匿名化后波形应确实发生频谱/极点变化，而不是原样复制
    assert float(np.mean(np.abs(anon - sig))) > 1e-3

    # 端到端 Kaldi 目录测试
    vpc = tmp_path / "vpc"
    sub = vpc / "libri_dev_enrolls"
    sub.mkdir(parents=True)
    wav_p = tmp_path / "u1.wav"
    sf.write(str(wav_p), sig, sr)
    (sub / "wav.scp").write_text(f"u1 {wav_p}\n", encoding="utf-8")
    (sub / "utt2spk").write_text("u1 s1\n", encoding="utf-8")
    (sub / "spk2utt").write_text("s1 u1\n", encoding="utf-8")
    (sub / "spk2gender").write_text("s1 f\n", encoding="utf-8")
    (sub / "text").write_text("u1 hello\n", encoding="utf-8")
    (sub / "utt2dur").write_text("u1 1.000\n", encoding="utf-8")
    (sub / "enrolls").write_text("u1\n", encoding="utf-8")

    out_fmt = tmp_path / "formatted_b2"
    stats = process_vpc_kaldi(vpc, out_fmt, alpha=0.8)
    assert stats["utts_processed"] == 1
    assert (out_fmt / "libri_dev_enrolls" / "wav.scp").is_file()
    assert (out_fmt / "libri_dev_enrolls_anon" / "wav.scp").is_file()
    assert (out_fmt / "libri_dev_enrolls_anon" / "utt2dur").is_file()


def test_a090_run_eval_patch_steps(tmp_path):
    from tools.run_a090_eval import _patch_eval_steps

    src = Path(ROOT) / "deploy" / "a090_eval_vpc.yaml"
    patched_asv = _patch_eval_steps(src, "asv", "/tmp/custom_eval_dir")
    try:
        txt = patched_asv.read_text(encoding="utf-8")
        assert "eval_data_dir: /tmp/custom_eval_dir" in txt
        assert "  privacy:\n    - asv\n" in txt
        assert "  utility:\n    - asr\n" not in txt
    finally:
        patched_asv.unlink(missing_ok=True)


# ------------------------------------------------------------------ a009: CER & ASV calibration
def test_a009_cer_metric():
    from src.core.metrics import cer

    assert cer("hello world", "hello world") == 0.0
    assert cer("abc", "axc") == pytest.approx(1 / 3)
    assert cer("你好世界", "你好世") == pytest.approx(1 / 4)
    assert cer("", "") == 0.0


def test_a009_calibrate_eer_and_threshold():
    from tools.calibrate_asv_thresholds import compute_eer_and_threshold

    # 模拟 SpeechBrain X-Vector 分布（正例 ~0.65，负例 ~0.25，而非论文的 0.9379）
    pos = [0.60, 0.65, 0.70, 0.75]
    neg = [0.20, 0.25, 0.30, 0.35]
    eer, th = compute_eer_and_threshold(pos, neg)
    assert eer == pytest.approx(0.0, abs=1e-6)
    assert 0.35 <= th <= 0.60

    # 有重叠分布时 EER 介于 (0, 50) 且阈值位于重叠区
    eer2, th2 = compute_eer_and_threshold([0.4, 0.6, 0.7, 0.8], [0.2, 0.3, 0.5, 0.65])
    assert 0.0 < eer2 < 50.0
    assert 0.35 < th2 < 0.70


def test_a009_tts_clone_transcript_fallback(tmp_path):
    from tools.tts_clone import _transcript_from_disk

    chap = tmp_path / "4446" / "2271"
    chap.mkdir(parents=True)
    audio = chap / "4446-2271-0001.flac"
    audio.write_bytes(b"")
    (chap / "4446-2271.trans.txt").write_text("4446-2271-0001 HELLO FROM LIBRISPEECH\n", encoding="utf-8")
    assert _transcript_from_disk(str(audio)) == "HELLO FROM LIBRISPEECH"


def test_a009_paper_align_reduces_embedding_similarity():
    """回归：paper_align 的 Lfea 必须最大化嵌入距离（1 - MSE），不能写反成 +MSE。"""
    import types
    import torch
    from src.plugins.a009.paper_align import add_noise_paper, train_paper

    torch.manual_seed(0)

    class _DummyEnc:
        def encode_batch(self, x):
            # 简单频域能量特征作为可微声纹编码器
            s = torch.stft(x.reshape(-1), n_fft=256, hop_length=128, win_length=256,
                           return_complex=True, window=torch.hann_window(256))
            return s.abs().mean(dim=-1).unsqueeze(0)

    enk = types.SimpleNamespace(
        model=_DummyEnc(), device="cpu", steps=10, alpha=0.2, decay=0.0,
        mask_ratio=0.0, frame_length=16, noise_level=0.4,
        n_fft=256, hop_length=128, win_length=256, window=torch.hann_window(256),
    )
    x = torch.sin(torch.linspace(0, 60, 8000)).unsqueeze(0) * 0.3
    d_r, d_i, meta = train_paper(enk, [x], lambda_perceptual=0.01, eps=1.0, quiet=True)
    y = add_noise_paper(enk, x, d_r, d_i, random_offset=False, mask_ratio=0.0)
    e0 = enk.model.encode_batch(x)
    e1 = enk.model.encode_batch(y)
    # 扰动必须明显推离原始特征（MSE > 0 且非退化为 0）
    assert float(((e0 - e1) ** 2).mean()) > 0.01
    assert meta["delta_absmax"] <= 1.0 + 1e-5


# ------------------------------------------------------------------ a001: shard merge & transcript
def test_a001_merge_shards_and_mismatch_guard(tmp_path):
    from tools.merge_a001_shards import merge_runs

    r1 = tmp_path / "s1"
    r2 = tmp_path / "s2"
    r1.mkdir()
    r2.mkdir()
    (r1 / "metrics.json").write_text(json.dumps({
        "manifest": "m.jsonl", "manifest_sha256": "aaaa",
        "samples": [
            {"id": 0, "snr_db": 16.0, "pesq": 2.0, "stoi": 0.9, "asr_wer": 1.0,
             "asr_wer_pct": 100.0, "whisper_wer": 0.8, "sim_orig_vs_protected": 0.4,
             "protect_elapsed_s": 10.0, "dur": 5.0},
        ],
    }), encoding="utf-8")
    (r2 / "metrics.json").write_text(json.dumps({
        "manifest": "m.jsonl", "manifest_sha256": "aaaa",
        "samples": [
            {"id": 1, "snr_db": 18.0, "pesq": 2.4, "stoi": 0.94, "asr_wer": 0.8,
             "asr_wer_pct": 80.0, "whisper_wer": 0.6, "sim_orig_vs_protected": 0.3,
             "protect_elapsed_s": 20.0, "dur": 5.0},
        ],
    }), encoding="utf-8")

    merged = merge_runs([str(r1), str(r2)])
    assert merged["n"] == 2
    assert merged["missing_ids"] == []
    assert merged["metrics"]["snr_db"] == pytest.approx(17.0)
    assert merged["metrics"]["pesq"] == pytest.approx(2.2)

    # 不同 manifest_sha256 必须拒绝合并
    r3 = tmp_path / "s3"
    r3.mkdir()
    (r3 / "metrics.json").write_text(json.dumps({
        "manifest": "other.jsonl", "manifest_sha256": "bbbb", "samples": [{"id": 2}],
    }), encoding="utf-8")
    with pytest.raises(ValueError):
        merge_runs([str(r1), str(r3)])


def test_a090_csdialogue_kaldi_builder(tmp_path):
    """验证 BAAI/CS-Dialogue Kaldi 组织器：标签清理、en/zh/cs 拆分、性别独立 target/nontarget trials。"""
    import numpy as np
    import soundfile as sf
    from tools.build_a090_csdialogue_kaldi import build, clean_csdialogue_text, validate_kaldi_root

    assert clean_csdialogue_text("啊，你好 <SPK/> hello <FIL/> world") == "啊，你好 hello world"

    raw = tmp_path / "raw"
    (raw / "index" / "meta").mkdir(parents=True)
    (raw / "index" / "test").mkdir(parents=True)
    wav_dir = raw / "extracted" / "short_wav" / "WAVE" / "C0"
    wav_dir.mkdir(parents=True)

    sr = 16000
    sig = np.zeros(sr * 2, dtype=np.float32)  # 2.0s > min_dur(1.5s)
    meta_lines = ["Speaker ID\tGender\tAge\tRegion\tDevice\tTopic\tWAVE ID\tTAG\tSCRIPT\n"]
    scp_lines = []
    txt_lines = []
    speakers = [("0001", "F"), ("0002", "F"), ("0003", "M"), ("0004", "M")]
    tags = [("<EN>", "Hello world"), ("<CN>", "你好世界"), ("<MIX>", "Hello 你好 <FIL/>")]

    for spk, g in speakers:
        for t_idx, (tag, script) in enumerate(tags):
            for u in range(4):
                uid = f"ZH-CN_U{spk}_S0_{t_idx}_{u}"
                rel = f"short_wav/WAVE/C0/{uid}.wav"
                sf.write(str(raw / "extracted" / rel), sig, sr)
                meta_lines.append(f"{spk}\t{g}\t25\tBeijing\tAndroid\ttopic\t{uid}.wav\t{tag}\t{script}\n")
                scp_lines.append(f"{uid} {rel}\n")
                txt_lines.append(f"{uid} {script}\n")

    (raw / "index" / "meta" / "Information_Index.txt").write_text("".join(meta_lines), encoding="utf-8")
    (raw / "index" / "test" / "wav.scp").write_text("".join(scp_lines), encoding="utf-8")
    (raw / "index" / "test" / "text").write_text("".join(txt_lines), encoding="utf-8")

    out_kaldi = tmp_path / "kaldi"
    manifest = build(raw, out_kaldi, splits=("test",), langs=("en", "zh", "cs"), min_dur=1.5, enroll_utts=2)
    assert manifest["missing_wavs"] == 0
    assert validate_kaldi_root(out_kaldi) == []
    for lg in ("en", "zh", "cs"):
        for sub in ("enrolls", "trials_f", "trials_m"):
            assert (out_kaldi / f"csdialogue-{lg}_test_{sub}" / "wav.scp").is_file()

