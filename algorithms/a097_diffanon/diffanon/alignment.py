"""Phone/word alignment interchange and frame-level hierarchical features."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


def phone_vocab_identity(vocab: dict[str, int]) -> str:
    """Stable digest for checking that extraction and inference share IDs."""
    items = sorted((str(k), int(v)) for k, v in vocab.items())
    ids = [value for _, value in items]
    if any(value <= 0 for value in ids) or len(set(ids)) != len(ids):
        raise ValueError("phone vocabulary IDs must be unique positive integers; 0 is reserved")
    canonical = json.dumps(items,
                           ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def read_jsonl_alignments(path: str | Path) -> dict[str, dict[str, Any]]:
    """Read one JSON object per line, indexed by path and basename.

    Each object has ``path``, ``phones`` (label/start/end/word_id), and
    ``words`` (start/end/text). Times are seconds relative to the WAV.
    """
    path = Path(path)
    records: dict[str, dict[str, Any]] = {}
    ambiguous_basenames: set[str] = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid alignment JSON at {path}:{line_number}: {exc}") from exc
        if not isinstance(record, dict) or not record.get("path"):
            raise ValueError(f"alignment at {path}:{line_number} needs a `path`")
        if not isinstance(record.get("phones"), list) or not isinstance(record.get("words"), list):
            raise ValueError(f"alignment at {path}:{line_number} needs `phones` and `words` arrays")
        key = Path(str(record["path"])).as_posix().casefold()
        basename = Path(str(record["path"])).name.casefold()
        if key in records:
            raise ValueError(f"duplicate alignment path at {path}:{line_number}")
        records[key] = record
        basename_key = f"\0basename:{basename}"
        if basename_key in ambiguous_basenames:
            continue
        if basename_key in records:
            records.pop(basename_key)
            ambiguous_basenames.add(basename_key)
        else:
            records[basename_key] = record
    if not records:
        raise ValueError(f"no alignment records in {path}")
    return records


def get_alignment(records: dict[str, dict[str, Any]], wav_path: str | Path,
                  manifest_path: str | Path) -> dict[str, Any]:
    """Resolve an alignment by manifest spelling first, then WAV basename."""
    wav_path = Path(wav_path)
    manifest_path = Path(manifest_path)
    candidates = [wav_path.resolve().as_posix().casefold()]
    try:
        candidates.append(wav_path.resolve().relative_to(
            manifest_path.parent.resolve()).as_posix().casefold())
    except ValueError:
        pass
    candidates.append(f"\0basename:{wav_path.name.casefold()}")
    try:
        return next(records[key] for key in candidates if key in records)
    except StopIteration as exc:
        if f"\0basename:{wav_path.name.casefold()}" not in records:
            raise KeyError(
                f"no unique phone/word alignment for {wav_path} (manifest {manifest_path}); "
                "use matching relative paths when basenames are duplicated"
            ) from exc
        raise


def scale_alignment_timing(alignment: dict[str, Any], scale: float) -> dict[str, Any]:
    """Return a copy whose phone/word times follow a time-stretched waveform."""
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("alignment scale must be a positive finite number")
    result = copy.deepcopy(alignment)
    for group in ("phones", "words"):
        items = result.get(group)
        if not isinstance(items, list):
            raise ValueError(f"alignment needs a `{group}` array")
        for item in items:
            try:
                item["start"] = float(item["start"]) * scale
                item["end"] = float(item["end"]) * scale
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{group[:-1]} interval needs numeric start/end") from exc
            # These optional fields are also expressed in seconds.
            for key in ("rhythm_duration", "rhythm_gap"):
                if key in item:
                    item[key] = float(item[key]) * scale
    return result


def canonicalize_word_timing(alignment: dict[str, Any], duration: float,
                             canonical_pause: float = 0.05) -> dict[str, Any]:
    """Replace source-specific word durations/gaps with a canonical schedule.

    The utterance's total duration and within-word phone proportions are kept;
    words receive equal duration and a fixed inter-word pause. Original word
    durations/gaps are retained only as rhythm-control attributes.
    """
    result = copy.deepcopy(alignment)
    words = result.get("words", [])
    phones = result.get("phones", [])
    if not words:
        raise ValueError("cannot canonicalize an alignment without words")
    if duration <= 0 or canonical_pause < 0:
        raise ValueError("duration must be positive and canonical_pause non-negative")
    source_words = [(float(word["start"]), float(word["end"])) for word in words]
    if any(end <= start for start, end in source_words):
        raise ValueError("word intervals must have positive duration")
    if any(a[0] < b[1] - 1e-6 for a, b in zip(source_words[1:], source_words[:-1])):
        raise ValueError("word intervals must be ordered and non-overlapping")
    start, end = source_words[0][0], source_words[-1][1]
    span = end - start
    source_gaps = [0.0] + [max(0.0, source_words[i][0] - source_words[i - 1][1])
                            for i in range(1, len(words))]
    # Do not invent pauses for aligners whose word intervals are contiguous.
    # Existing measurable pauses are normalized to a fixed target gap.
    canonical_gaps = [0.0] + [canonical_pause if gap >= 0.01 else 0.0
                              for gap in source_gaps[1:]]
    total_pause = sum(canonical_gaps)
    if total_pause > span / 2:
        scale = (span / 2) / total_pause
        canonical_gaps = [gap * scale for gap in canonical_gaps]
        total_pause = sum(canonical_gaps)
    word_duration = (span - total_pause) / len(words)
    if word_duration <= 0:
        raise ValueError("word intervals are too dense to canonicalize")

    cursor = start
    canonical_words = []
    source_to_canonical_x = [0.0]
    source_to_canonical_y = [0.0]
    for index, (word, (old_start, old_end)) in enumerate(zip(words, source_words)):
        old_gap = source_gaps[index]
        new_word = dict(word)
        new_word["start"] = cursor
        new_word["end"] = cursor + word_duration
        new_word["word_id"] = index
        new_word["rhythm_duration"] = old_end - old_start
        new_word["rhythm_gap"] = old_gap
        canonical_words.append(new_word)
        source_to_canonical_x.extend([old_start, old_end])
        source_to_canonical_y.extend([new_word["start"], new_word["end"]])
        cursor = new_word["end"] + (canonical_gaps[index + 1]
                                     if index + 1 < len(words) else 0.0)
    source_to_canonical_x.append(duration)
    source_to_canonical_y.append(duration)

    for phone in phones:
        phone_start, phone_end = float(phone["start"]), float(phone["end"])
        declared = phone.get("word_id")
        word_index = int(declared) if declared is not None else -1
        if word_index < 0 or word_index >= len(words):
            midpoint = (phone_start + phone_end) / 2
            word_index = next((i for i, (a, b) in enumerate(source_words)
                               if a <= midpoint < b), -1)
        if word_index >= 0:
            old_start, old_end = source_words[word_index]
            new_start = float(canonical_words[word_index]["start"])
            new_end = float(canonical_words[word_index]["end"])
            scale = (new_end - new_start) / (old_end - old_start)
            phone["start"] = new_start + (phone_start - old_start) * scale
            phone["end"] = new_start + (phone_end - old_start) * scale
            phone["word_id"] = word_index
        else:
            phone["start"] = float(np.interp(phone_start, source_to_canonical_x,
                                             source_to_canonical_y))
            phone["end"] = float(np.interp(phone_end, source_to_canonical_x,
                                           source_to_canonical_y))
            phone.pop("word_id", None)
    result["words"] = canonical_words
    return result


def warp_frames_to_canonical(features, source_alignment: dict[str, Any],
                             canonical_alignment: dict[str, Any], duration: float):
    """Time-warp a frame sequence from source to canonical word timing.

    Linear interpolation is used on latent/continuous features. Tensor inputs
    return tensors on the original device and with the original dtype.
    """
    import torch

    is_tensor = isinstance(features, torch.Tensor)
    values = features.detach().cpu().numpy() if is_tensor else np.asarray(features)
    if values.ndim != 2:
        raise ValueError("features to warp must have shape [frames,dim]")
    src_words, dst_words = source_alignment["words"], canonical_alignment["words"]
    if len(src_words) != len(dst_words):
        raise ValueError("source and canonical alignment word counts differ")
    source_knots = [0.0]
    target_knots = [0.0]
    for src, dst in zip(src_words, dst_words):
        source_knots.extend([float(src["start"]), float(src["end"])])
        target_knots.extend([float(dst["start"]), float(dst["end"])])
    source_knots.append(duration)
    target_knots.append(duration)
    # Sampling at the destination grid requires the inverse time map.
    destination_times = (np.arange(values.shape[0], dtype=np.float64) + 0.5) * duration / values.shape[0]
    source_times = np.interp(destination_times, target_knots, source_knots)
    source_centers = (np.arange(values.shape[0], dtype=np.float64) + 0.5) * duration / values.shape[0]
    warped = np.stack([np.interp(source_times, source_centers, values[:, dim])
                       for dim in range(values.shape[1])], axis=1)
    warped = warped.astype(values.dtype, copy=False)
    return torch.as_tensor(warped, device=features.device, dtype=features.dtype) if is_tensor else warped


def frame_alignment_features(alignment: dict[str, Any], frames: int, duration: float,
                             phone_vocab: dict[str, int]) -> dict[str, np.ndarray]:
    """Project interval annotations to codec frames.

    ``phone_ids`` uses 0 for padding/unknown, ``word_ids`` uses 0 for pauses,
    and word position/boundary plus three utterance-normalized rhythm tracks
    are returned as dense arrays.
    """
    if frames <= 0 or duration <= 0:
        raise ValueError("frames and duration must be positive")
    phones = alignment["phones"]
    words = alignment["words"]
    if not phones or not words:
        raise ValueError("alignment must contain at least one phone and one word")

    def interval(item: dict[str, Any], label: str) -> tuple[float, float]:
        try:
            start, end = float(item["start"]), float(item["end"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{label} interval needs numeric start/end") from exc
        if not np.isfinite(start + end) or start < 0 or end <= start or end > duration + 0.05:
            raise ValueError(f"invalid {label} interval [{start}, {end}] for duration {duration}")
        return start, min(end, duration)

    word_intervals = [interval(item, "word") for item in words]
    phone_intervals = [interval(item, "phone") for item in phones]
    if any(a[0] < b[1] - 1e-6 for a, b in zip(word_intervals[1:], word_intervals[:-1])):
        raise ValueError("word intervals must be ordered and non-overlapping")
    if any(a[0] < b[1] - 1e-6 for a, b in zip(phone_intervals[1:], phone_intervals[:-1])):
        raise ValueError("phone intervals must be ordered and non-overlapping")

    centers = (np.arange(frames, dtype=np.float64) + 0.5) * duration / frames
    phone_ids = np.zeros(frames, dtype=np.int64)
    word_ids = np.zeros(frames, dtype=np.int64)
    word_position = np.zeros(frames, dtype=np.float32)
    word_boundary = np.zeros(frames, dtype=np.float32)
    rhythm = np.zeros((frames, 3), dtype=np.float32)

    duration_values = np.asarray([
        float(word.get("rhythm_duration", end - start))
        for word, (start, end) in zip(words, word_intervals)
    ])
    durations = np.asarray([end - start for start, end in word_intervals])
    median_duration = max(float(np.median(duration_values)), duration / frames)
    previous_end = 0.0
    for index, ((start, end), word) in enumerate(zip(word_intervals, words)):
        mask = (centers >= start) & (centers < end)
        wid = index + 1
        word_ids[mask] = wid
        word_position[mask] = np.clip((centers[mask] - start) / (end - start), 0.0, 1.0)
        if mask.any():
            first = int(np.flatnonzero(mask)[0])
            word_boundary[first] = 1.0
        gap = float(word.get("rhythm_gap", max(0.0, start - previous_end)))
        phrase_position = index / max(len(words) - 1, 1)
        rhythm[mask, 0] = np.log(max(duration_values[index] / median_duration, 1e-4))
        rhythm[mask, 1] = np.log1p(gap / 0.1)
        rhythm[mask, 2] = phrase_position
        previous_end = end

    for item, (start, end) in zip(phones, phone_intervals):
        label = str(item.get("label", ""))
        if label in phone_vocab:
            pid = int(phone_vocab[label])
        elif label.lower() in {"sil", "sp", "spn", "pau", "<sil>"}:
            pid = 0
        else:
            raise ValueError(f"phone label {label!r} is missing from the phone vocabulary")
        if "word_id" in item:
            try:
                wid = int(item["word_id"]) + 1
            except (ValueError, TypeError) as exc:
                raise ValueError(f"phone word_id must be an integer: {item['word_id']}") from exc
        else:
            wid = 0
        mask = (centers >= start) & (centers < end)
        phone_ids[mask] = pid
        # Keep word intervals as the canonical word segmentation. When phone
        # alignment supplies a word index, reject accidental cross-word spans.
        if wid and mask.any() and np.any(word_ids[mask] != wid):
            raise ValueError(f"phone {label!r} crosses/mismatches its declared word interval")

    return {"phone_ids": phone_ids, "word_ids": word_ids,
            "word_position": word_position, "word_boundary": word_boundary,
            "rhythm": rhythm}


def center_prosody_within_words(prosody: np.ndarray, word_ids: np.ndarray) -> np.ndarray:
    """Remove each word's static MPM offset while retaining within-word contour."""
    if prosody.ndim != 2 or word_ids.shape != (prosody.shape[0],):
        raise ValueError("prosody must be [frames,dim] and word_ids [frames]")
    out = prosody.copy()
    out[word_ids == 0] = 0.0
    for wid in np.unique(word_ids):
        if wid == 0:
            continue
        mask = word_ids == wid
        out[mask] -= out[mask].mean(axis=0, keepdims=True)
    return out.astype(np.float32, copy=False)
