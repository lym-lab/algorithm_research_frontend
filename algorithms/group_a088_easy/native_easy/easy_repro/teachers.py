import json
from pathlib import Path

import numpy as np
import torch

from .data import fingerprint, read_audio, read_manifest, sha256_file
from .model import HOP, RATE


def teacher_signature(path, files):
    path = Path(path)
    return {name: sha256_file(path / name) for name in files}


WAVLM_FILES = ("pytorch_model.bin", "config.json", "preprocessor_config.json")
EMOTION_FILES = ("emotion2vec_base.pt", "config.yaml", "configuration.json")


class WavLMTeacher:
    def __init__(self, model_dir, device):
        from transformers import AutoFeatureExtractor, WavLMModel

        self.extractor = AutoFeatureExtractor.from_pretrained(model_dir, local_files_only=True)
        self.model = WavLMModel.from_pretrained(model_dir, local_files_only=True).eval().to(device)
        self.device = device

    @torch.inference_mode()
    def __call__(self, audio):
        audio = np.pad(audio, (0, max(0, 400 - len(audio))))
        inputs = self.extractor(audio, sampling_rate=RATE, return_tensors="pt")
        states = self.model(**inputs.to(self.device), output_hidden_states=True).hidden_states
        return states[6][0].float().cpu().numpy()


class EmotionTeacher:
    def __init__(self, model_dir, device):
        from funasr import AutoModel

        model_dir = Path(model_dir).resolve()
        if not (model_dir / "emotion2vec_base.pt").is_file():
            raise FileNotFoundError(f"emotion2vec_base.pt missing in {model_dir}")
        self.model = AutoModel(model=str(model_dir), device=str(device), disable_update=True, trust_remote_code=False,
                               disable_pbar=True, ngpu=int(str(device).startswith("cuda")))

    @torch.inference_mode()
    def __call__(self, audio):
        audio = np.pad(audio, (0, max(0, 400 - len(audio))))
        result = self.model.generate(input=audio, fs=RATE, granularity="frame", extract_embedding=True)
        features = np.asarray(result[0]["feats"], dtype=np.float32)
        if features.ndim != 2 or not len(features) or not np.isfinite(features).all():
            raise ValueError(f"Expected finite frame-level emotion features, got {features.shape}")
        return features


def nearest_centers(frames, centers, chunk=2048):
    square = np.einsum("ij,ij->i", centers, centers)
    return np.concatenate([(square - 2 * values @ centers.T).argmin(axis=1)
                           for values in np.split(frames, np.arange(chunk, len(frames), chunk))])


def fit_kmeans(args):
    from sklearn.cluster import MiniBatchKMeans

    if not 2 <= args.clusters <= args.max_frames or args.frames_per_utterance <= 0:
        raise ValueError("Invalid semantic clustering limits")
    rows = read_manifest(args.manifest)
    rng = np.random.default_rng(args.seed)
    teacher = WavLMTeacher(args.wavlm, args.device)
    samples, count = [], 0
    for index in rng.permutation(len(rows)):
        frames = teacher(read_audio(rows[index]["audio"]))
        n = min(len(frames), args.frames_per_utterance, args.max_frames - count)
        samples.append(frames[rng.choice(len(frames), n, replace=False)])
        count += n
        if count == args.max_frames:
            break
    if count < args.clusters:
        raise ValueError(f"Only {count} selected frames for {args.clusters} clusters")
    model = MiniBatchKMeans(n_clusters=args.clusters, n_init=3, batch_size=4096, random_state=args.seed)
    model.fit(np.concatenate(samples))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as stream:
        np.save(stream, model.cluster_centers_.astype(np.float32), allow_pickle=False)
    metadata = {"wavlm": teacher_signature(args.wavlm, WAVLM_FILES), "layer": 6,
                "centers_sha256": sha256_file(args.output), "manifest": fingerprint(rows), "seed": args.seed}
    args.output.with_suffix(args.output.suffix + ".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Fitted {args.clusters} centers on {count} WavLM layer-6 frames")


def align(frames, samples):
    # Approximate both teachers on a 50 Hz grid, with nearest edge replication.
    count = (samples + HOP - 1) // HOP
    index = np.arange(count).clip(max=len(frames) - 1)
    return frames[index]


def cache_features(args):
    rows = read_manifest(args.manifest)
    centers = np.load(args.centers, allow_pickle=False)
    if centers.ndim != 2 or len(centers) < 2:
        raise ValueError("Invalid semantic centers")
    if len(centers) > np.iinfo(np.uint16).max + 1:
        raise ValueError("Too many centers for the uint16 cache")
    center_hash = sha256_file(args.centers)
    wavlm_signature = teacher_signature(args.wavlm, WAVLM_FILES)
    cluster_meta = args.centers.with_suffix(args.centers.suffix + ".json")
    if cluster_meta.is_file():
        fitted = json.loads(cluster_meta.read_text(encoding="utf-8"))
        if fitted["centers_sha256"] != center_hash or fitted["layer"] != 6 or fitted["wavlm"] != wavlm_signature:
            raise ValueError("Semantic centers do not match WavLM layer 6")
    args.output.mkdir(parents=True, exist_ok=True)
    state_file = args.output / "cache-state.json"
    metadata_file = args.output / "metadata.json"
    state = {"manifest": fingerprint(rows), "centers_sha256": center_hash,
             "wavlm": wavlm_signature, "emotion2vec": teacher_signature(args.emotion2vec, EMOTION_FILES),
             "tokens": len(centers), "version": 1}
    if state_file.exists() and json.loads(state_file.read_text(encoding="utf-8")) != state:
        raise ValueError("Cache belongs to different inputs. Select a fresh directory.")
    state_file.write_text(json.dumps(state, indent=2), encoding="utf-8")
    if metadata_file.exists() and all((args.output / f"{row['id']}.npz").is_file() for row in rows):
        print(f"Cache already contains {len(rows)} training utterances")
        return
    wavlm = WavLMTeacher(args.wavlm, args.device)
    emotion = EmotionTeacher(args.emotion2vec, args.device)
    dimension = None
    for i, row in enumerate(rows, 1):
        path = args.output / f"{row['id']}.npz"
        if path.exists():
            if dimension is None:
                with np.load(path, allow_pickle=False) as saved:
                    dimension = saved["emotion"].shape[-1]
            continue
        audio = read_audio(row["audio"])
        semantic = nearest_centers(align(wavlm(audio), len(audio)), centers)
        emotional = align(emotion(audio), len(audio))
        if dimension is not None and dimension != emotional.shape[-1]:
            raise ValueError(f"emotion2vec width changed in {row['id']}")
        dimension = emotional.shape[-1]
        temporary = path.with_suffix(".part")
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, samples=len(audio), semantic=semantic.astype(np.uint16),
                                emotion=emotional.astype(np.float16))
        temporary.replace(path)
        if i % 100 == 0 or i == len(rows):
            print(f"Cached {i}/{len(rows)} utterances", flush=True)
    metadata_file.write_text(json.dumps(dict(state, emotion_dim=dimension), indent=2), encoding="utf-8")
