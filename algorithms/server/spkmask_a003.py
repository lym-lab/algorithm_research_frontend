"""A003 SpeakerMask：论文 4.3 节 speaker-level defense 的复现。

论文做法（ACSAC 2023, 4.3）：
  1) 收集同一个说话人的 K 条语音，对每条跑一遍 SampleMask 搜索，得到策略序列 D_k；
  2) 汇总全部 (block, mask) 对的出现次数 m_i，按 m_i 降序排成固定序列 D'；
  3) 对该说话人的**未见**语音，按 D' 顺序逐对施加（speaker mask 每块 32 带），
     直到失真 ΔQd 超出预算 τd；越界时对当前块做带宽二分，把剩余预算用掉（对应仓库 ite_spkmask）。

仓库原实现只写了逐条搜（speakermask.py），且 ite_spkmask 引用了未定义的 emb_ori/mask_path，
这里把「聚合 D'」和「对新语音套用」两步补完（apply 部分重写，语义与原 ite_spkmask 一致）。

用法：
    python server/spkmask_a003.py derive --speaker p287 --train 001 002 003 --rounds 2 --repeat 1
    python server/spkmask_a003.py test   --speaker p287 --test 005 006 007 008
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf

import a003_service as S  # 复用 sys.path 设置、parameters 的 argv 保护、模型加载

from data_utils import mel_load, mel2wav
from defense import mask_search_test
from defense_utils import SpectrogramMask, generate_mask_params
from inference import chous_infer
from resemblyzer import preprocess_wav

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = S._ACSAC_DIR / "examples"
ARGS = S._A003_ARGS
OUT_DIR = ROOT / "results" / "a003"
STRATEGY_JSON = OUT_DIR / "spkmask_strategy.json"


def _wav_from_mel(xd: np.ndarray) -> np.ndarray:
    return mel2wav(
        xd.T, ARGS.sample_rate, ARGS.preemph, ARGS.n_fft, ARGS.hop_length,
        ARGS.win_length, ARGS.n_mels, ARGS.ref_db, ARGS.max_db, ARGS.top_db,
    )


def _delta_qd(encoder, emb_ori: np.ndarray, xd: np.ndarray, tmp_wav: Path) -> float:
    """失真度量 ΔQd = 1 - cos(原语音嵌入, 保护后语音嵌入)。"""
    sf.write(str(tmp_wav), _wav_from_mel(xd), ARGS.sample_rate)
    emb = encoder.embed_utterance(preprocess_wav(tmp_wav))
    return float(1.0 - np.inner(emb_ori, emb))


# ----------------------------------------------------------------------------- derive
def cmd_derive(svc: S.A003Service, speaker: str, ids: list[str], rounds: int,
               repeat: int, tau_d: float, append: bool = False) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    work = OUT_DIR / "spkmask_runs"
    work.mkdir(parents=True, exist_ok=True)
    # append 模式：复用已搜过的样本，只对新增样本跑搜索，再整体重算投票
    old: dict[str, dict] = {}
    if append and STRATEGY_JSON.exists():
        prev = json.loads(STRATEGY_JSON.read_text(encoding="utf-8"))
        if prev.get("speaker") == speaker:
            old = {rec["sid"]: rec for rec in prev.get("per_sample_masks", [])}
            print(f"[derive] 复用已有 {len(old)} 条：{sorted(old)}", flush=True)
    per_sample = []
    votes: Counter = Counter()
    t_all = time.time()
    for sid in ids:
        if sid in old:
            per_sample.append(old[sid])
            for pair in old[sid]["mask"]:
                votes[(int(pair[0]), str(pair[1]))] += 1
            continue
        tgt = EXAMPLES / f"{speaker}_{sid}.wav"
        if not tgt.exists():
            raise FileNotFoundError(tgt)
        ns = argparse.Namespace(**vars(ARGS))
        ns.system = "chou"
        ns.b_num = 16
        ns.repeat = repeat
        ns.tau_d = tau_d
        ns.max_epochs = rounds
        ns.load_es = False

        raw = work / f"raw_{sid}.wav"
        t0 = time.time()
        sample_mask, _xd = mask_search_test(
            ns, str(tgt), str(S.DEFAULT_CONTENT), None, str(raw),
            str(work / f"mask_{sid}.wav"), str(work / f"mask_infer_{sid}.wav"),
            None, svc._encoder, {"model": svc._model, "attr": svc._attr},
        )
        pairs = [[int(b), str(m)] for b, m in sample_mask]
        per_sample.append({"sid": sid, "mask": pairs, "seconds": round(time.time() - t0, 1)})
        for b, m in pairs:
            votes[(b, m)] += 1
        print(f"[derive] {speaker}_{sid}: {pairs}  ({time.time() - t0:.0f}s)", flush=True)

    strategy = [{"block": b, "mask": m, "votes": c} for (b, m), c in votes.most_common()]
    payload = {
        "speaker": speaker,
        "train_ids": list(ids),
        "K": len(ids),
        "rounds": rounds,
        "repeat": repeat,
        "tau_d": tau_d,
        "per_sample_masks": per_sample,
        "strategy": strategy,
        "derive_seconds": round(time.time() - t_all, 1),
    }
    STRATEGY_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[derive] strategy ({len(strategy)} pairs) -> {STRATEGY_JSON}")
    for item in strategy:
        print(f"    block {item['block']:>2}  {item['mask']:<4}  votes={item['votes']}")


# ------------------------------------------------------------------------------- test
def apply_speaker_strategy(encoder, tgt_path: Path, strategy: list[dict], tau_d: float,
                           rou: float, work: Path) -> tuple[np.ndarray, list[str], float]:
    """把 ranked strategy 逐对套到一条新语音上；返回 (修改后的 mel, 实际施加的对, 最终 ΔQd)。"""
    xd = mel_load(str(tgt_path))
    emb_ori = encoder.embed_utterance(preprocess_wav(tgt_path))
    tmp = work / "tmp_apply.wav"
    applied: list[str] = []
    last_dqd = 0.0

    for item in strategy:
        blk, mask = item["block"], item["mask"]
        params = generate_mask_params(blk, mask, ARGS)
        # speaker mask：每个频块 32 带（spk_m=True）
        cand = SpectrogramMask(xd, ARGS.b_num, 0, True).apply_mask(**params)
        dqd = _delta_qd(encoder, emb_ori, cand, tmp)
        if dqd <= tau_d:
            xd = cand
            applied.append(f"{blk}:{mask}")
            last_dqd = dqd
            continue

        # 越界：对这一对做带宽二分（0..32 带），用掉剩余预算
        low, high = 0, 32
        best = None
        for _ in range(100):
            width = (low + high) // 2
            if width <= 0:
                break
            cand2 = SpectrogramMask(xd, ARGS.b_num, width, True).apply_mask(**params)
            dqd2 = _delta_qd(encoder, emb_ori, cand2, tmp)
            if tau_d - rou < dqd2 < tau_d + rou:
                best = (cand2, width, dqd2)
                break
            if dqd2 <= tau_d:
                if best is None or dqd2 > best[2]:
                    best = (cand2, width, dqd2)
                low = width
            else:
                high = width
            if high - low <= 1:
                break
        if best is not None:
            xd = best[0]
            applied.append(f"{blk}:{mask}(w={best[1]})")
            last_dqd = best[2]
        break

    return xd, applied, last_dqd


def cmd_test(svc: S.A003Service, speaker: str, ids: list[str], tau_d: float) -> None:
    payload = json.loads(STRATEGY_JSON.read_text(encoding="utf-8"))
    strategy = payload["strategy"]
    if payload["speaker"] != speaker:
        raise SystemExit(f"strategy is for speaker {payload['speaker']}, not {speaker}")
    overlap = set(payload["train_ids"]) & set(ids)
    if overlap:
        raise SystemExit(f"test ids overlap train ids: {sorted(overlap)}")

    runs = OUT_DIR / "spkmask_test"
    runs.mkdir(parents=True, exist_ok=True)
    csv_path = OUT_DIR / "spkmask_results.csv"
    rows = []
    rou = ARGS.rou
    for sid in ids:
        tgt = EXAMPLES / f"{speaker}_{sid}.wav"
        work = runs / f"{speaker}_{sid}"
        work.mkdir(parents=True, exist_ok=True)
        t0 = time.time()

        # 防御前：原始语音的合成相似度
        raw_infer = work / "raw_infer.wav"
        chous_infer(str(S.DEFAULT_CONTENT), str(tgt), str(raw_infer),
                    model=svc._model, attr=svc._attr)
        qi_before = float(S._emb_simi(str(tgt), str(raw_infer), svc._encoder))

        # 套用说话人级策略
        xd, applied, dqd = apply_speaker_strategy(svc._encoder, tgt, strategy, tau_d, rou, work)
        prot = work / "protected.wav"
        sf.write(str(prot), _wav_from_mel(xd), ARGS.sample_rate)

        # 防御后：从保护语音再合成一次
        prot_infer = work / "protected_infer.wav"
        chous_infer(str(S.DEFAULT_CONTENT), str(prot), str(prot_infer),
                    model=svc._model, attr=svc._attr)
        qi_after = float(S._emb_simi(str(tgt), str(prot_infer), svc._encoder))

        thres = float(ARGS.thres)
        row = {
            "speaker": speaker, "sid": sid,
            "seconds": round(sf.info(str(tgt)).duration, 2),
            "QI_before": round(qi_before, 4), "QI_after": round(qi_after, 4),
            "delta_Qd": round(dqd, 4),
            "attack_before": qi_before > thres, "attack_after": qi_after > thres,
            "applied": " ".join(applied),
            "n_pairs": len(applied),
            "total_seconds": round(time.time() - t0, 1),
        }
        rows.append(row)
        print(f"[test] {speaker}_{sid}: QI {qi_before:.3f} -> {qi_after:.3f}  dQd={dqd:.3f}  "
              f"attack {row['attack_before']}->{row['attack_after']}  pairs={applied}  "
              f"({row['total_seconds']:.0f}s)", flush=True)

    new = not csv_path.exists()
    fields = ["speaker", "sid", "seconds", "QI_before", "QI_after", "delta_Qd",
              "attack_before", "attack_after", "applied", "n_pairs", "total_seconds"]
    with csv_path.open("w" if new else "a", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        if new:
            w.writeheader()
        w.writerows(rows)
    print(f"[test] wrote {csv_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["derive", "test"])
    ap.add_argument("--speaker", default="p287")
    ap.add_argument("--train", nargs="+", default=["001", "002", "003"])
    ap.add_argument("--test", nargs="+", default=["005", "006", "007", "008"])
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--tau_d", type=float, default=0.06)
    ap.add_argument("--append", action="store_true", help="复用已有样本结果，只搜新增样本")
    args = ap.parse_args()

    svc = S.A003Service()
    svc._ensure_loaded()
    if args.cmd == "derive":
        cmd_derive(svc, args.speaker, args.train, args.rounds, args.repeat, args.tau_d,
                   append=args.append)
    else:
        cmd_test(svc, args.speaker, args.test, args.tau_d)


if __name__ == "__main__":
    main()
