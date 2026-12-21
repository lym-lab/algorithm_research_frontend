"""单音频输入的课程平台适配器。仅允许项目清单中的固定参考，不接受用户路径。"""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from .recording_sync import align_recording
from .phase_sync import SR, PhaseConfig, phase_resample, recover_phase
from .wm import payload_to_bits

ROOT = Path(__file__).resolve().parents[2]
SAMPLES = ROOT/"public/samples/a054_dear/field"
if not (SAMPLES/"manifest.json").exists():
    SAMPLES = ROOT/"dist/samples/a054_dear/field"


def process_field(model, audio, rate, parameters, graphic):
    task = parameters["operation"]
    if task not in ("field_music", "field_speech"):
        raise ValueError("请选择本轮语音或音乐实录")
    if parameters.get("channel") != "clean":
        raise ValueError("实录请选原样，不再加入模拟失真。")
    if len(audio)/rate < 11.3:
        raise ValueError("请选择包含完整 11.34 秒播放段的录音。")
    key = task.removeprefix("field_")
    manifest = json.loads((SAMPLES/"manifest.json").read_text(encoding="utf8"))
    item = next(row for row in manifest["items"] if row["key"] == key)
    path = SAMPLES/f"A054-{key}-v17.wav"
    if sha256(path.read_bytes()).hexdigest() != item["sha256"]:
        raise ValueError("参考文件校验失败。")
    source, sr = sf.read(path,dtype="float32")
    if sr != SR or len(source) != 500000:
        raise ValueError("参考文件格式异常。")
    rec = phase_resample(audio,rate,SR)
    try:
        coarse = align_recording(source,rec,SR)
        recovered = recover_phase(model,source,rec,coarse.offset,PhaseConfig(compare_unfiltered=True))
    except ValueError as exc:
        raise ValueError("同步失败，请核对播放素材和录音完整性。") from exc
    # 以下为事后计分。参考文本和标注不传入同步与候选排序。
    expected = payload_to_bits(item["payload"])
    rows = []
    checks = []
    for label, candidate in zip(("Band-pass 1-3 kHz", "Full band"),recovered["candidates"],strict=True):
        same = np.asarray(candidate["bits"]) == expected
        hits = int(same.sum())
        rows.append((f"{label}    {hits}/100", np.where(same,1,-1).tolist()))
        checks.append(dict(**candidate, matches=hits, body_matches=int(same[8:].sum()),ber=(100-hits)/100))
    use_filtered = recovered["band_hz"] is not None
    score = checks[0 if use_filtered else 1]["matches"]
    selected = "1–3 kHz 带通" if use_filtered else "原频带"
    summary = f"Selected {'band-pass' if use_filtered else 'full band'}   /   {score} of 100 bits"
    pic = graphic("A054    /    Recorded audio, marked reference",summary,rows,
                  "Blue = match    Orange = error    |    Selection by model output before scoring")
    message = (
        f"{item['title']}的参考辅助解码结果。固定带通读对 {checks[0]['matches']}/100 位，"
        f"自动选频采用{selected}，读对 {score}/100 位。"
    )
    report = dict(mode="marked_reference", model="v17",reference_sha256=item["sha256"],
                  target=item["payload"],expected=expected.tolist(), checks=checks, selected=selected, matches=score,
                  band_policy=recovered["band_policy"], anchors=recovered["anchors"],
                  delay_span_ms=recovered["delay_span_ms"], offset_s=recovered["offset_s"])
    return message,[("image","逐位对照","bits.png",pic)],report
