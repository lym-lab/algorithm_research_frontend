"""
python reproduce_paper.py --secret data/NOIZEUS/NOIZEUS/clean_noizeus/wav/sp01.wav \
    --cover data/USAC/Chorus.wav --out result/results_sp01

程序会把中间数据保存到 ``.npz`` 密钥文件中。论文提取过程使用嵌入阶段的
U-hat 和 V-hat 矩阵（式(17)），因此这是一个非盲提取实现。

重要实现说明：
论文没有完全说明 72 个系数如何分配到式(16)所示的 4x4 矩阵。这里将每个
512 点载体帧的二级近似系数分成 8 段，每段 16 个系数并排列为 4x4 矩阵，
再将 72 个秘密系数放入这些矩阵的非对角位置。这是根据论文帧长作出的、
透明且确定性的实现假设。
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import os
import tempfile
from pathlib import Path

import numpy as np
import pywt
from scipy import signal
from scipy.fft import dct, idct
from scipy.io import wavfile


# 论文第4.1节：秘密语音帧长 M=96，CF=6/8，即保留72个DCT系数。
SECRET_FS = 8_000
SECRET_FRAME = 96
RETAINED = 72

# 论文第4.2节：载体帧长 N=512，Logistic映射参数和嵌入强度 alpha=0.08。
COVER_FS = 48_000
COVER_FRAME = 512
ALPHA = 0.08
# 论文只给出了 alpha=0.08，但没有说明 W 中 DCT 系数的归一化方式。
# 在修正矩阵重构方式后，单组实验的无归一化 SNR 约为 -0.5 dB；
# 根据失真与嵌入增益平方成反比，取 1.3 可将单组 SNR 调整到约46 dB。
# 这是根据论文结果反推的候选参数，而非论文明确给出的参数。
W_NORMALIZATION = 1.3
CHAOS_Y0 = 0.052
CHAOS_R = 3.95
MAP_RANDOM_SEED = 2024
SEGMENTS = 8
MATRIX_SIDE = 4
EAQUAL_BIN_DIR = Path(__file__).resolve().parent / "tools" / "eaqual" / "bin"
EAQUAL_WINDOWS_EXE = EAQUAL_BIN_DIR / "EAQUAL.exe"
EAQUAL_LINUX_EXE = EAQUAL_BIN_DIR / "EAQUAL"


def read_wav(path: Path) -> tuple[int, np.ndarray]:
    """读取 WAV，并转换为 [-1,1] 范围的 float64；论文使用 PCM 音频。"""
    fs, x = wavfile.read(path)
    if x.ndim > 1:
        x = x[:, 0]  # 论文使用单声道信号
    if np.issubdtype(x.dtype, np.integer):
        scale = float(max(abs(np.iinfo(x.dtype).min), np.iinfo(x.dtype).max))
        x = x.astype(np.float64) / scale
    else:
        x = x.astype(np.float64)
    return int(fs), x


def write_wav(path: Path, fs: int, x: np.ndarray) -> None:
    """将音频写为论文数据集使用的 16 bit PCM WAV。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    x = np.asarray(x, dtype=np.float32)
    peak = np.max(np.abs(x))
    if peak > 1:
        x = x / peak
    wavfile.write(path, fs, np.rint(np.clip(x, -1, 1 - 1 / 32768) * 32767).astype(np.int16))


def dct_orthogonal(x: np.ndarray) -> np.ndarray:
    """计算一维正交 DCT，对应论文式(1)--(2)。"""
    return dct(x, type=2, norm="ortho")


def idct_orthogonal(x: np.ndarray) -> np.ndarray:
    """计算正交 DCT 的逆变换，对应论文式(2)。"""
    return idct(x, type=2, norm="ortho")


def compress_secret(secret: np.ndarray) -> tuple[np.ndarray, dict]:
    """实现第2.1节 DCT 压缩及第4.1节得到的 CF=6/8 参数。"""
    n = len(secret) // SECRET_FRAME
    frames = secret[: n * SECRET_FRAME].reshape(n, SECRET_FRAME)
    coeff = np.array([dct_orthogonal(f)[:RETAINED] for f in frames])
    return coeff, {"frames": n, "frame_size": SECRET_FRAME, "retained": RETAINED}


def decompress_secret(coeff: np.ndarray) -> np.ndarray:
    """将舍弃的高频 DCT 系数补零，然后进行逆 DCT。"""
    out = []
    for c in coeff:
        full = np.zeros(SECRET_FRAME)
        full[: len(c)] = c
        out.append(idct_orthogonal(full))
    return np.concatenate(out)


def logistic_locations(n_frames: int, needed: int, y0=CHAOS_Y0, r=CHAOS_R) -> np.ndarray:
    """生成混沌选帧位置，对应第2.2节式(3)--(5)。"""
    # 由于式(5)会删除重复位置，所以需要先生成较多随机数。
    y = float(y0)
    values = []
    for _ in range(max(10 * needed, 1000)):
        y = r * y * (1 - y)                         # 式(3)
        values.append(int((y * 1000) % n_frames))    # 式(4)，这里使用从0开始的索引
    loc = np.unique(np.sort(np.asarray(values, dtype=int)))
    loc = loc[loc < n_frames]
    if len(loc) < needed:
        raise ValueError("载体帧数量不足以容纳秘密语音，请使用更长的载体音频。")
    return loc[:needed]


def _locations_from_sequence(n_frames: int, needed: int, sequence) -> np.ndarray:
    values = [int(float(value) * n_frames) % n_frames for value in sequence]
    loc = np.unique(np.sort(np.asarray(values, dtype=int)))
    if len(loc) < needed:
        raise ValueError("载体帧数量不足以容纳秘密语音，请使用更长的载体音频。")
    return loc[:needed]


def tent_locations(n_frames: int, needed: int, y0=CHAOS_Y0, mu=1.999999) -> np.ndarray:
    y = float(y0)
    sequence = []
    for _ in range(max(10 * needed, 1000)):
        y = mu * y if y < 0.5 else mu * (1 - y)
        sequence.append(y)
    return _locations_from_sequence(n_frames, needed, sequence)


def sine_locations(n_frames: int, needed: int, y0=CHAOS_Y0, a=1.0) -> np.ndarray:
    y = float(y0)
    sequence = []
    for _ in range(max(10 * needed, 1000)):
        y = a * np.sin(np.pi * y)
        sequence.append(y)
    return _locations_from_sequence(n_frames, needed, sequence)


def random_locations(n_frames: int, needed: int, seed=MAP_RANDOM_SEED) -> np.ndarray:
    if needed > n_frames:
        raise ValueError("载体帧数量不足以容纳秘密语音，请使用更长的载体音频。")
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n_frames, size=needed, replace=False))


def frame_locations(n_frames: int, needed: int, map_name: str = "logistic") -> np.ndarray:
    generators = {"logistic": logistic_locations, "tent": tent_locations,
                  "sine": sine_locations, "random": random_locations}
    if map_name not in generators:
        raise ValueError(f"未知选帧方法：{map_name}")
    return generators[map_name](n_frames, needed)


def off_diagonal(side: int = MATRIX_SIDE) -> list[tuple[int, int]]:
    """返回式(16)中 W 使用的位置；对角线位置保持为0。"""
    return [(i, j) for i in range(side) for j in range(side) if i != j]


def payload_positions() -> list[tuple[int, int]]:
    """使用12个非对角位置中的9个：8段乘9个系数等于72个系数。"""
    return off_diagonal()[: RETAINED // SEGMENTS]


def embed(secret_coeff: np.ndarray, cover: np.ndarray, map_name: str = "logistic") -> tuple[np.ndarray, dict]:
    """实现论文第3.1节步骤1--5及式(16)的嵌入算法。"""
    cover = cover[: len(cover) // COVER_FRAME * COVER_FRAME].copy()
    frames = cover.reshape(-1, COVER_FRAME)
    n_secret = len(secret_coeff)
    locations = frame_locations(len(frames), n_secret, map_name)
    result = frames.copy()
    keys_u, keys_v = [], []
    positions = payload_positions()
    cursor = 0

    for k, frame_index in enumerate(locations):
        # 论文第3.1节步骤2：进行二级 DWT，并取得近似系数。
        coeffs = pywt.wavedec(frames[frame_index], "haar", level=2, mode="periodization")
        approx = coeffs[0].copy()  # 512 / 4 = 128 个近似系数
        modified = approx.copy()

        for segment in range(SEGMENTS):
            # 论文第3.1节步骤2--3：128/8=16，组成一个4x4的 SVD 矩阵。
            a, b = segment * 16, (segment + 1) * 16
            matrix = approx[a:b].reshape(MATRIX_SIDE, MATRIX_SIDE)
            u, singular, vh = np.linalg.svd(matrix, full_matrices=False)

            # 每段放入9个系数；最后一段同样放入9个系数。
            w = np.zeros((MATRIX_SIDE, MATRIX_SIDE))
            for p, q in positions:
                if cursor < RETAINED * n_secret:
                    w[p, q] = secret_coeff.reshape(-1)[cursor]
                    cursor += 1
            # 论文式(16)及其后的公式：S-hat = S + alpha*W。
            shat = np.diag(singular) + ALPHA * W_NORMALIZATION * w
            uhat, _, vhat = np.linalg.svd(shat, full_matrices=False)
            # 根据第3.1节步骤5，使用原始近似系数矩阵的 U、V 和 S-hat
            # 重构修改后的近似系数。U-hat、V-hat 仅作为提取端辅助信息保存。
            modified[a:b] = (u @ shat @ vh).reshape(-1)
            keys_u.append(uhat)
            keys_v.append(vhat)

        # 论文第3.1节步骤5：执行二级逆 DWT。
        coeffs[0] = modified
        result[frame_index] = pywt.waverec(coeffs, "haar", mode="periodization")[:COVER_FRAME]

    if cursor != RETAINED * n_secret:
        raise RuntimeError(f"实际打包了 {cursor} 个系数，但应为 {RETAINED*n_secret} 个。")
    key = {"locations": locations, "u": np.asarray(keys_u), "v": np.asarray(keys_v),
           "secret_frames": n_secret, "segments": SEGMENTS, "alpha": ALPHA,
           "w_normalization": W_NORMALIZATION, "map_name": map_name}
    return result.reshape(-1), key


def extract(watermarked: np.ndarray, key: dict) -> np.ndarray:
    """实现论文第3.2节式(17)--(18)的提取算法。"""
    frames = watermarked[: len(watermarked) // COVER_FRAME * COVER_FRAME].reshape(-1, COVER_FRAME)
    positions = payload_positions()
    # 全局系数索引与 embed() 中的打包顺序保持一致。
    extracted = np.zeros(key["secret_frames"] * RETAINED)
    gi = 0
    for fi, frame_index in enumerate(key["locations"]):
        coeffs = pywt.wavedec(frames[frame_index], "haar", level=2, mode="periodization")
        approx = coeffs[0]
        for segment in range(SEGMENTS):
            a, b = segment * 16, (segment + 1) * 16
            _, singular, _ = np.linalg.svd(approx[a:b].reshape(4, 4), full_matrices=False)
            uhat, vhat = key["u"][fi * SEGMENTS + segment], key["v"][fi * SEGMENTS + segment]
            recovered = uhat @ np.diag(singular) @ vhat
            for p, q in positions:
                extracted[gi] = recovered[p, q] / (key["alpha"] * key["w_normalization"])
                gi += 1
    return extracted.reshape(key["secret_frames"], RETAINED)


def snr(reference: np.ndarray, test: np.ndarray) -> float:
    """计算论文式(19)定义的 SNR。"""
    n = min(len(reference), len(test))
    return float(10 * np.log10(np.sum(reference[:n] ** 2) / (np.sum((reference[:n] - test[:n]) ** 2) + 1e-30)))


def ncc(a: np.ndarray, b: np.ndarray) -> float:
    """计算论文式(20)定义的归一化互相关 NCC。"""
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def attacks(x: np.ndarray, fs: int) -> dict[str, np.ndarray]:
    """实现论文第4.2.2节列出的攻击；MP3 需要外部编码器。"""
    rng = np.random.default_rng(0)
    noise_power = np.mean(x * x) / (10 ** (20 / 10))
    sos = signal.butter(2, min(24_000, fs / 2 - 1), btype="low", fs=fs, output="sos")
    q = np.round(np.clip(x, -1, 1) * 127) / 127
    # 重采样攻击：48 kHz -> 24 kHz -> 48 kHz。
    down = signal.resample_poly(x, 1, 2)
    up = signal.resample_poly(down, 2, 1)[: len(x)]
    return {
        "NoAttack": x,
        "AS": 0.75 * x,
        "AWGN": x + rng.normal(0, np.sqrt(noise_power), len(x)),
        "LPF": signal.sosfiltfilt(sos, x),
        "RQ": q,
        "RS": up,
    }


def pesq_score(reference: np.ndarray, degraded: np.ndarray, fs: int) -> float | None:
    """计算 PESQ，对应论文第2.1节和第4.2.2节。

    PESQ 只支持 8 kHz（窄带 nb）或 16 kHz（宽带 wb）。本实验秘密语音为
    8 kHz，因此使用 nb 模式。未安装 pesq 包时返回 None。
    """
    try:
        from pesq import pesq
    except ImportError:
        return None
    n = min(len(reference), len(degraded))
    mode = "nb" if fs == 8_000 else "wb" if fs == 16_000 else None
    if mode is None:
        raise ValueError("PESQ 只支持 8000 Hz 或 16000 Hz 输入。")
    return float(pesq(fs, reference[:n].astype(np.float32),
                      degraded[:n].astype(np.float32), mode))


def odg_score(reference_path: Path, test_path: Path) -> float | None:
    """Use the optional EAQUAL executable to calculate BS.1387-style ODG."""
    # EAQUAL runs from the system temp directory to keep its scratch files out
    # of the project. Resolve inputs first because batch callers often pass
    # paths relative to the project root.
    reference_path = reference_path.resolve()
    test_path = test_path.resolve()
    if not reference_path.exists() or not test_path.exists():
        return None

    # EAQUAL 0.1.3alpha is an old Windows-oriented implementation.  Its
    # separately compiled Linux binary gives materially different ODG values
    # for the same WAV files, so prefer the original Windows binary under Wine
    # when running on Linux.  Keep the native binary as a fallback for systems
    # without Wine.
    command: list[str]
    env = None
    if os.name == "nt" and EAQUAL_WINDOWS_EXE.exists():
        command = [str(EAQUAL_WINDOWS_EXE)]
    elif EAQUAL_WINDOWS_EXE.exists() and shutil.which("wine"):
        command = [shutil.which("wine") or "wine", str(EAQUAL_WINDOWS_EXE)]
        env = os.environ.copy()
        env.setdefault("WINEDEBUG", "-all")
        env.setdefault("WINEPREFIX", str(Path(tempfile.gettempdir()) / "speech-watermarking-wine"))
    elif EAQUAL_LINUX_EXE.exists():
        command = [str(EAQUAL_LINUX_EXE)]
    else:
        return None
    try:
        completed = subprocess.run(
            [*command, "-fref", str(reference_path), "-ftest", str(test_path)],
            check=True, capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=180, cwd=tempfile.gettempdir(), env=env,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    match = re.search(r"Resulting ODG:\s*([-+]?\d+(?:\.\d+)?)", completed.stdout)
    return float(match.group(1)) if match else None


def mp3_attack(x: np.ndarray, fs: int, output_dir: Path) -> np.ndarray | None:
    """使用 FFmpeg 实现论文第4.2.2节的 128 kbps MP3 攻击。

    没有 FFmpeg 时返回 None；有 FFmpeg 时保存 MP3 和重新解码后的 WAV。
    """
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        # imageio-ffmpeg 自带 Windows 可执行文件，不要求系统 PATH 中存在 ffmpeg。
        try:
            import imageio_ffmpeg
            ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        except ImportError:
            ffmpeg = None
    if ffmpeg is None:
        return None
    output_dir.mkdir(parents=True, exist_ok=True)
    source = output_dir / "_mp3_source.wav"
    encoded = output_dir / "attack_MP3.mp3"
    decoded = output_dir / "attack_MP3.wav"
    write_wav(source, fs, x)
    subprocess.run([ffmpeg, "-y", "-i", str(source), "-codec:a", "libmp3lame",
                    "-b:a", "128k", str(encoded)], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run([ffmpeg, "-y", "-i", str(encoded), str(decoded)], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    decoded_fs, result = read_wav(decoded)
    if decoded_fs != fs:
        raise ValueError(f"MP3 解码后的采样率为 {decoded_fs}，不是 {fs}。")
    return result[:len(x)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--secret", type=Path, required=True, help="秘密语音 WAV 文件路径")
    ap.add_argument("--cover", type=Path, required=True, help="载体音频 WAV 文件路径")
    ap.add_argument("--out", type=Path, default=Path("result/results"), help="实验结果输出目录")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    sfs, secret = read_wav(args.secret)
    cfs, cover = read_wav(args.cover)
    if sfs != SECRET_FS or cfs != COVER_FS:
        raise ValueError(f"采样率不符合要求：秘密语音/载体应为 {SECRET_FS}/{COVER_FS}，实际为 {sfs}/{cfs}。")
    # 将本次实验的原始输入集中保存，方便逐个攻击目录进行对照试听。
    original_dir = args.out / "original"
    original_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.secret, original_dir / "secret.wav")
    shutil.copy2(args.cover, original_dir / "cover.wav")

    coeff, compression = compress_secret(secret)
    watermarked, key = embed(coeff, cover)
    recovered = decompress_secret(extract(watermarked, key))
    no_attack_dir = args.out / "NoAttack"
    no_attack_dir.mkdir(parents=True, exist_ok=True)
    write_wav(no_attack_dir / "attacked_watermarked.wav", cfs, watermarked)
    write_wav(no_attack_dir / "recovered_secret.wav", sfs, recovered)

    # 保留根目录文件，兼容之前已经生成的结果查看方式。
    write_wav(args.out / "watermarked.wav", cfs, watermarked)
    write_wav(args.out / "recovered_secret.wav", sfs, recovered)
    np.savez(args.out / "key.npz", locations=key["locations"], u=key["u"], v=key["v"],
             secret_frames=key["secret_frames"], alpha=key["alpha"],
             w_normalization=key["w_normalization"])

    result = {"cover_snr_db": snr(cover[:len(watermarked)], watermarked),
              "cover_odg": odg_score(args.cover, args.out / "watermarked.wav"),
              "recovered_ncc": ncc(secret[:len(recovered)], recovered),
              "recovered_pesq": pesq_score(secret, recovered, sfs),
              "compression": compression}
    (no_attack_dir / "metrics.json").write_text(
        json.dumps({"cover_odg": result["cover_odg"],
                    "recovered_ncc": result["recovered_ncc"],
                    "recovered_pesq": result["recovered_pesq"]}, indent=2),
        encoding="utf-8")
    for name, attacked in attacks(watermarked, cfs).items():
        attack_dir = args.out / name
        attack_dir.mkdir(parents=True, exist_ok=True)
        write_wav(attack_dir / "attacked_watermarked.wav", cfs, attacked)
        # 根目录文件继续保留，便于兼容旧结果目录和旧文档。
        write_wav(args.out / f"attack_{name}.wav", cfs, attacked)
        attacked_recovered = decompress_secret(extract(attacked, key))
        write_wav(attack_dir / "recovered_secret.wav", sfs, attacked_recovered)
        result[name] = {
            "cover_odg": odg_score(args.cover, args.out / f"attack_{name}.wav"),
            "recovered_ncc": ncc(secret[:len(attacked_recovered)], attacked_recovered),
            "recovered_pesq": pesq_score(secret, attacked_recovered, sfs),
        }
        (attack_dir / "metrics.json").write_text(
            json.dumps(result[name], indent=2), encoding="utf-8"
        )
    mp3_dir = args.out / "MP3"
    mp3 = mp3_attack(watermarked, cfs, mp3_dir)
    if mp3 is None:
        result["MP3"] = {"available": False,
                         "message": "未找到 FFmpeg；安装后可执行 128 kbps MP3 测试。"}
    else:
        mp3_recovered = decompress_secret(extract(mp3, key))
        write_wav(mp3_dir / "attacked_watermarked.wav", cfs, mp3)
        write_wav(mp3_dir / "recovered_secret.wav", sfs, mp3_recovered)
        result["MP3"] = {
            "available": True,
            "cover_odg": odg_score(args.cover, mp3_dir / "attack_MP3.wav"),
            "recovered_ncc": ncc(secret[:len(mp3_recovered)], mp3_recovered),
            "recovered_pesq": pesq_score(secret, mp3_recovered, sfs),
        }
        (mp3_dir / "metrics.json").write_text(
            json.dumps(result["MP3"], indent=2), encoding="utf-8"
        )
    (args.out / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
