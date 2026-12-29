"""Dialogue-level timing control and long-waveform utilities.

The utterance diffusion model remains responsible for acoustic generation.
This module removes cross-utterance conversational habits by planning a new
turn timeline, while retaining turn order, content units, and stable
pseudo-speaker assignments at the orchestration layer.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch import Tensor
import torch.nn.functional as F


DIALOGUE_CONTEXT_NAMES = (
    "turn_position",
    "speaker_change",
    "target_response_gap",
    "target_turn_duration",
    "content_units",
    "previous_turn_duration",
    "next_speaker_change",
    "same_speaker_run",
)
DIALOGUE_CONTEXT_ID = hashlib.sha256(
    ("diffanon-dialogue-context-v1:" + ",".join(DIALOGUE_CONTEXT_NAMES)).encode("utf-8")
).hexdigest()


@dataclass
class DialogueTurn:
    start: float
    end: float
    speaker: str
    turn_id: str = ""
    text: str = ""
    phones: list[dict[str, Any]] = field(default_factory=list)
    words: list[dict[str, Any]] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return self.end - self.start

    @property
    def content_units(self) -> float:
        # Forced-aligned word units are more reliable than whitespace for
        # languages such as Chinese and Japanese.
        if self.words:
            return float(len(self.words))
        words = [token for token in self.text.strip().split() if token]
        if words:
            return float(len(words))
        return 0.0

    def alignment(self) -> dict[str, Any] | None:
        if not self.phones or not self.words:
            return None
        return {"path": self.turn_id, "phones": self.phones, "words": self.words}


@dataclass
class DialogueTimingConfig:
    duration_strength: float = 0.70
    gap_strength: float = 1.0
    min_stretch: float = 0.80
    max_stretch: float = 1.25
    response_gap: float | None = None
    continuation_gap: float | None = None
    minimum_gap: float = 0.04
    maximum_gap: float = 1.20

    def validate(self) -> None:
        if not 0.0 <= self.duration_strength <= 1.0:
            raise ValueError("duration_strength must be in [0,1]")
        if not 0.0 <= self.gap_strength <= 1.0:
            raise ValueError("gap_strength must be in [0,1]")
        if self.min_stretch <= 0 or self.max_stretch < self.min_stretch:
            raise ValueError("invalid stretch range")
        if self.minimum_gap < 0 or self.maximum_gap < self.minimum_gap:
            raise ValueError("invalid gap range")
        for value in (self.response_gap, self.continuation_gap):
            if value is not None and value < 0:
                raise ValueError("canonical gaps must be non-negative")


@dataclass
class ControlledTurn:
    source: DialogueTurn
    source_gap: float
    target_start: float
    target_end: float
    target_gap: float
    target_duration: float
    stretch: float
    context: np.ndarray


def _localize_intervals(items: Sequence[dict[str, Any]], turn_start: float,
                        duration: float) -> list[dict[str, Any]]:
    localized: list[dict[str, Any]] = []
    for item in items:
        value = dict(item)
        start, end = float(value["start"]), float(value["end"])
        # Accept either turn-relative or conversation-absolute annotations.
        if end > duration + 0.05 and turn_start - 0.05 <= start <= end:
            start, end = start - turn_start, end - turn_start
        start, end = max(0.0, start), min(duration, end)
        if end <= start:
            continue
        value["start"], value["end"] = start, end
        localized.append(value)
    return localized


def read_dialogue_turns(path: str | Path, audio_duration: float | None = None) -> list[DialogueTurn]:
    """Read a JSON object/list or JSONL turn annotation.

    Required fields are ``start``, ``end``, and ``speaker``. Optional phone and
    word intervals may be relative to the turn or absolute in the conversation.
    Overlapping turns are rejected because a mono mixture cannot be separated
    safely without source stems.
    """
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            records = parsed.get("turns")
            if records is None:
                records = [parsed]
        else:
            records = parsed
    except json.JSONDecodeError:
        records = [json.loads(line) for line in text.splitlines()
                   if line.strip() and not line.lstrip().startswith("#")]
    if not isinstance(records, list) or not records:
        raise ValueError(f"{path} contains no dialogue turns")
    turns: list[DialogueTurn] = []
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"turn {index} must be a JSON object")
        try:
            start, end = float(record["start"]), float(record["end"])
            speaker = str(record["speaker"]).strip()
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"turn {index} needs numeric start/end and speaker") from exc
        if not speaker or not math.isfinite(start + end) or start < 0 or end <= start:
            raise ValueError(f"invalid turn {index}: [{start},{end}] speaker={speaker!r}")
        if audio_duration is not None and end > audio_duration + 0.05:
            raise ValueError(f"turn {index} ends beyond the audio duration")
        duration = end - start
        phones = _localize_intervals(record.get("phones", []), start, duration)
        words = _localize_intervals(record.get("words", []), start, duration)
        # Reindex word IDs after localization so hierarchical alignment stays valid.
        for word_index, word in enumerate(words):
            word["word_id"] = word_index
        for phone in phones:
            midpoint = (float(phone["start"]) + float(phone["end"])) / 2
            matched = next((i for i, word in enumerate(words)
                            if float(word["start"]) <= midpoint < float(word["end"])), None)
            if matched is not None:
                phone["word_id"] = matched
        turns.append(DialogueTurn(
            start=start, end=end, speaker=speaker,
            turn_id=str(record.get("id", f"turn{index:04d}")),
            text=str(record.get("text", "")), phones=phones, words=words,
        ))
    turns.sort(key=lambda item: (item.start, item.end))
    for previous, current in zip(turns, turns[1:]):
        if current.start < previous.end - 1e-4:
            raise ValueError(
                f"overlapping turns {previous.turn_id!r}/{current.turn_id!r}; "
                "provide separated stems or non-overlapping diarization"
            )
    return turns


def energy_vad_turns(waveform: Tensor, sample_rate: int = 16_000,
                     frame_ms: float = 30.0, hop_ms: float = 10.0,
                     threshold_db: float = -35.0, min_speech: float = 0.25,
                     min_silence: float = 0.20, max_turn: float = 15.0) -> list[DialogueTurn]:
    """Dependency-light energy VAD for a single-speaker long recording."""
    x = waveform.detach().float().cpu().flatten()
    frame = max(8, round(frame_ms * sample_rate / 1000))
    hop = max(1, round(hop_ms * sample_rate / 1000))
    if x.numel() < frame:
        x = F.pad(x, (0, frame - x.numel()))
    frames = x.unfold(0, frame, hop)
    db = 10.0 * frames.square().mean(dim=-1).clamp_min(1e-10).log10()
    relative = db - db.max()
    noise_floor = float(torch.quantile(db, 0.20))
    active = (relative >= threshold_db) & (db >= noise_floor + 6.0)
    max_silence_frames = max(1, round(min_silence * sample_rate / hop))
    # Fill short inactive holes between active frames.
    indices = torch.flatnonzero(active).tolist()
    for left, right in zip(indices, indices[1:]):
        if right - left - 1 <= max_silence_frames:
            active[left:right + 1] = True
    segments: list[tuple[int, int]] = []
    start = None
    for index in range(active.numel() + 1):
        if index < active.numel() and bool(active[index]) and start is None:
            start = index
        if start is not None and (index == active.numel() or not bool(active[index])):
            begin = start * hop
            end = min(x.numel(), (index - 1) * hop + frame)
            if (end - begin) / sample_rate >= min_speech:
                segments.append((begin, end))
            start = None
    turns: list[DialogueTurn] = []
    maximum = max(1, round(max_turn * sample_rate))
    for begin, end in segments:
        cursor = begin
        while cursor < end:
            boundary = min(end, cursor + maximum)
            turns.append(DialogueTurn(
                start=cursor / sample_rate, end=boundary / sample_rate,
                speaker="speaker0", turn_id=f"turn{len(turns):04d}",
            ))
            cursor = boundary
    if not turns:
        raise ValueError("energy VAD found no speech; provide explicit --turns")
    return turns


def _robust_median(values: Sequence[float], fallback: float,
                   lower: float, upper: float) -> float:
    usable = [float(value) for value in values if math.isfinite(value) and value >= 0]
    value = float(np.median(usable)) if usable else fallback
    return float(np.clip(value, lower, upper))


class DialogueTimingController:
    """Normalize turn duration and response timing without reordering content."""
    def __init__(self, cfg: DialogueTimingConfig | None = None):
        self.cfg = cfg or DialogueTimingConfig()
        self.cfg.validate()

    def plan(self, turns: Sequence[DialogueTurn]) -> list[ControlledTurn]:
        if not turns:
            raise ValueError("dialogue needs at least one turn")
        durations = np.asarray([turn.duration for turn in turns], dtype=np.float64)
        units = np.asarray([turn.content_units for turn in turns], dtype=np.float64)
        with_units = units > 0
        seconds_per_unit = _robust_median(
            (durations[with_units] / units[with_units]).tolist(),
            fallback=float(np.median(durations)), lower=0.08, upper=2.0,
        )
        median_duration = _robust_median(durations.tolist(), 1.5, 0.25, 20.0)
        source_gaps = [0.0] + [max(0.0, turns[i].start - turns[i - 1].end)
                               for i in range(1, len(turns))]
        change_gaps = [source_gaps[i] for i in range(1, len(turns))
                       if turns[i].speaker != turns[i - 1].speaker]
        same_gaps = [source_gaps[i] for i in range(1, len(turns))
                     if turns[i].speaker == turns[i - 1].speaker]
        response_gap = (self.cfg.response_gap if self.cfg.response_gap is not None
                        else _robust_median(change_gaps, 0.25, 0.10, 0.70))
        continuation_gap = (self.cfg.continuation_gap if self.cfg.continuation_gap is not None
                            else _robust_median(same_gaps, 0.12, 0.04, 0.35))

        target_durations: list[float] = []
        for turn, duration, content_units in zip(turns, durations, units):
            neutral = content_units * seconds_per_unit if content_units > 0 else median_duration
            neutral = max(0.20, neutral)
            strength = self.cfg.duration_strength
            target = math.exp((1.0 - strength) * math.log(duration)
                              + strength * math.log(neutral))
            stretch = float(np.clip(target / duration,
                                    self.cfg.min_stretch, self.cfg.max_stretch))
            target_durations.append(float(duration * stretch))
        target_gaps = [0.0]
        for index in range(1, len(turns)):
            neutral = response_gap if turns[index].speaker != turns[index - 1].speaker \
                else continuation_gap
            original = source_gaps[index]
            target = ((1.0 - self.cfg.gap_strength) * original
                      + self.cfg.gap_strength * neutral)
            target_gaps.append(float(np.clip(
                target, self.cfg.minimum_gap, self.cfg.maximum_gap,
            )))

        starts: list[float] = []
        cursor = 0.0
        for index, duration in enumerate(target_durations):
            if index:
                cursor += target_gaps[index]
            starts.append(cursor)
            cursor += duration
        run_lengths: list[int] = []
        run = 0
        for index, turn in enumerate(turns):
            run = run + 1 if index and turn.speaker == turns[index - 1].speaker else 1
            run_lengths.append(run)
        maximum_units = max(float(units.max()), 1.0)
        controlled: list[ControlledTurn] = []
        for index, turn in enumerate(turns):
            previous_duration = target_durations[index - 1] if index else median_duration
            position = index / max(len(turns) - 1, 1)
            speaker_change = float(index > 0 and turn.speaker != turns[index - 1].speaker)
            next_change = float(index + 1 < len(turns)
                                and turns[index + 1].speaker != turn.speaker)
            context = np.asarray([
                2.0 * position - 1.0,
                speaker_change,
                math.log1p(target_gaps[index] / 0.25),
                math.log(max(target_durations[index] / median_duration, 1e-4)),
                math.log1p(units[index]) / math.log1p(maximum_units),
                math.log(max(previous_duration / median_duration, 1e-4)),
                next_change,
                min(run_lengths[index] / 4.0, 1.0),
            ], dtype=np.float32)
            controlled.append(ControlledTurn(
                source=turn, source_gap=source_gaps[index],
                target_start=starts[index],
                target_end=starts[index] + target_durations[index],
                target_gap=target_gaps[index],
                target_duration=target_durations[index],
                stretch=target_durations[index] / turn.duration,
                context=context,
            ))
        return controlled


def _speaker_timing_profile(turns: Sequence[DialogueTurn], durations: Sequence[float],
                            gaps: Sequence[float]) -> dict[str, dict[str, float | int]]:
    groups: dict[str, dict[str, list[float]]] = {}
    for turn, duration, gap in zip(turns, durations, gaps):
        bucket = groups.setdefault(turn.speaker, {"duration": [], "gap": [], "rate": []})
        bucket["duration"].append(float(duration))
        if gap > 0:
            bucket["gap"].append(float(gap))
        if turn.content_units > 0:
            bucket["rate"].append(turn.content_units / max(float(duration), 1e-4))
    result: dict[str, dict[str, float | int]] = {}
    for speaker, values in groups.items():
        result[speaker] = {
            "turns": len(values["duration"]),
            "median_duration": float(np.median(values["duration"])),
            "median_response_gap": float(np.median(values["gap"])) if values["gap"] else 0.0,
            "median_content_rate": float(np.median(values["rate"])) if values["rate"] else 0.0,
        }
    return result


def _profile_dispersion(profile: dict[str, dict[str, float | int]], key: str) -> float:
    values = np.asarray([float(item[key]) for item in profile.values()], dtype=np.float64)
    if values.size < 2 or abs(float(values.mean())) < 1e-8:
        return 0.0
    return float(values.std() / abs(values.mean()))


def dialogue_timing_report(controlled: Sequence[ControlledTurn]) -> dict[str, Any]:
    turns = [item.source for item in controlled]
    source_profile = _speaker_timing_profile(
        turns, [turn.duration for turn in turns], [item.source_gap for item in controlled],
    )
    target_profile = _speaker_timing_profile(
        turns, [item.target_duration for item in controlled], [item.target_gap for item in controlled],
    )
    return {
        "context_id": DIALOGUE_CONTEXT_ID,
        "context_names": list(DIALOGUE_CONTEXT_NAMES),
        "source_duration": max(turn.end for turn in turns),
        "target_duration": controlled[-1].target_end,
        "source_speaker_profiles": source_profile,
        "target_speaker_profiles": target_profile,
        "source_duration_dispersion": _profile_dispersion(source_profile, "median_duration"),
        "target_duration_dispersion": _profile_dispersion(target_profile, "median_duration"),
        "source_gap_dispersion": _profile_dispersion(source_profile, "median_response_gap"),
        "target_gap_dispersion": _profile_dispersion(target_profile, "median_response_gap"),
        "turns": [{
            "id": item.source.turn_id,
            "speaker": item.source.speaker,
            "source_start": item.source.start,
            "source_end": item.source.end,
            "source_gap": item.source_gap,
            "target_start": item.target_start,
            "target_end": item.target_end,
            "target_gap": item.target_gap,
            "stretch": item.stretch,
            "context": item.context.tolist(),
        } for item in controlled],
    }


def pitch_preserving_time_stretch(waveform: Tensor, target_samples: int,
                                  n_fft: int = 512, hop_length: int = 128) -> Tensor:
    """Phase-vocoder duration adjustment with approximately stable pitch."""
    x = waveform.detach().float().flatten()
    target_samples = int(target_samples)
    if target_samples <= 0:
        raise ValueError("target_samples must be positive")
    if x.numel() == target_samples:
        return x.clone()
    if x.numel() < n_fft:
        n_fft = max(32, 1 << int(math.floor(math.log2(max(x.numel(), 32)))))
        hop_length = max(8, n_fft // 4)
    window = torch.hann_window(n_fft, device=x.device, dtype=x.dtype)
    spectrum = torch.stft(
        x, n_fft=n_fft, hop_length=hop_length, win_length=n_fft,
        window=window, return_complex=True, center=True,
    )
    rate = x.numel() / target_samples
    time_steps = torch.arange(
        0, max(spectrum.shape[-1] - 1, 1), rate,
        device=x.device, dtype=x.dtype,
    )
    if time_steps.numel() == 0:
        return F.interpolate(x[None, None], size=target_samples,
                             mode="linear", align_corners=False)[0, 0]
    index = time_steps.floor().long()
    alpha = (time_steps - index).view(1, -1)
    padded = F.pad(spectrum, (0, 2))
    first, second = padded[:, index], padded[:, index + 1]
    magnitude = (1.0 - alpha) * first.abs() + alpha * second.abs()
    phase_advance = torch.linspace(
        0, math.pi * hop_length, spectrum.shape[0],
        device=x.device, dtype=x.dtype,
    )[:, None]
    phase = second.angle() - first.angle() - phase_advance
    phase = phase - 2 * math.pi * torch.round(phase / (2 * math.pi))
    phase = phase + phase_advance
    initial = spectrum[:, :1].angle()
    phase = torch.cat((initial, phase[:, :-1]), dim=-1).cumsum(dim=-1)
    stretched = torch.polar(magnitude, phase)
    output = torch.istft(
        stretched, n_fft=n_fft, hop_length=hop_length, win_length=n_fft,
        window=window, center=True, length=target_samples,
    )
    return output.nan_to_num().clamp(-1.0, 1.0)


def chunk_ranges(waveform: Tensor, sample_rate: int, max_seconds: float,
                 search_seconds: float = 0.75,
                 preferred_boundaries: Sequence[float] | None = None) \
        -> list[tuple[int, int]]:
    """Split a long turn at word boundaries, falling back to low energy.

    Preferred boundaries are turn-relative seconds. Every returned range is
    at most ``max_seconds`` apart from single-sample rounding.
    """
    x = waveform.detach().float().flatten()
    maximum = max(1, round(max_seconds * sample_rate))
    if x.numel() <= maximum:
        return [(0, x.numel())]
    search = max(1, round(search_seconds * sample_rate))
    rms_window = max(8, round(0.04 * sample_rate))
    preferred = sorted({round(float(value) * sample_rate)
                        for value in (preferred_boundaries or ())
                        if math.isfinite(float(value)) and 0 < float(value) * sample_rate < x.numel()})
    ranges: list[tuple[int, int]] = []
    start = 0
    while x.numel() - start > maximum:
        nominal = start + maximum
        word_candidates = [value for value in preferred
                           if start + maximum // 2 <= value <= nominal]
        if word_candidates:
            boundary = word_candidates[-1]
            ranges.append((start, boundary))
            start = boundary
            continue
        left = max(start + maximum // 2, nominal - search)
        right = min(x.numel() - rms_window, nominal - rms_window // 2)
        if right < left:
            boundary = nominal
            ranges.append((start, boundary))
            start = boundary
            continue
        candidates = x[left:right + rms_window].square().unfold(0, rms_window, rms_window // 2)
        offset = int(candidates.mean(dim=-1).argmin()) * (rms_window // 2)
        boundary = min(nominal, left + offset + rms_window // 2)
        ranges.append((start, boundary))
        start = boundary
    ranges.append((start, x.numel()))
    return ranges


def slice_alignment(alignment: dict[str, Any], start: float, end: float) -> dict[str, Any]:
    """Crop a turn-relative alignment for one long-turn chunk."""
    if end <= start:
        raise ValueError("alignment slice must have positive duration")
    words = []
    source_words = alignment.get("words", [])
    index_map: dict[int, int] = {}
    for old_index, item in enumerate(source_words):
        left, right = max(start, float(item["start"])), min(end, float(item["end"]))
        if right <= left:
            continue
        value = dict(item)
        value["start"], value["end"] = left - start, right - start
        value["word_id"] = len(words)
        index_map[old_index] = len(words)
        words.append(value)
    phones = []
    for item in alignment.get("phones", []):
        left, right = max(start, float(item["start"])), min(end, float(item["end"]))
        if right <= left:
            continue
        value = dict(item)
        value["start"], value["end"] = left - start, right - start
        old_word = int(value.get("word_id", -1))
        if old_word in index_map:
            value["word_id"] = index_map[old_word]
        else:
            midpoint = (left + right) / 2 - start
            match = next((i for i, word in enumerate(words)
                          if float(word["start"]) <= midpoint < float(word["end"])), None)
            if match is not None:
                value["word_id"] = match
        phones.append(value)
    if not words or not phones:
        raise ValueError("long-turn split produced a chunk without aligned words/phones")
    return {"path": alignment.get("path", ""), "words": words, "phones": phones}


def concatenate_chunks(chunks: Sequence[Tensor], crossfade_samples: int = 80) -> Tensor:
    if not chunks:
        return torch.empty(0)
    result = chunks[0].flatten()
    for chunk in chunks[1:]:
        chunk = chunk.flatten().to(result)
        overlap = min(crossfade_samples, result.numel() // 4, chunk.numel() // 4)
        if overlap <= 0:
            result = torch.cat((result, chunk))
            continue
        fade = torch.linspace(0.0, 1.0, overlap, device=result.device, dtype=result.dtype)
        middle = result[-overlap:] * (1.0 - fade) + chunk[:overlap] * fade
        result = torch.cat((result[:-overlap], middle, chunk[overlap:]))
    return result


def assemble_dialogue(controlled: Sequence[ControlledTurn], audio: Sequence[Tensor],
                      sample_rate: int, fade_ms: float = 5.0) -> Tensor:
    if len(controlled) != len(audio):
        raise ValueError("controlled turns and audio counts differ")
    length = max(1, math.ceil(controlled[-1].target_end * sample_rate))
    output = torch.zeros(length, dtype=torch.float32)
    weight = torch.zeros_like(output)
    fade_samples = max(0, round(fade_ms * sample_rate / 1000))
    for item, value in zip(controlled, audio):
        start = round(item.target_start * sample_rate)
        target = max(1, round(item.target_duration * sample_rate))
        value = pitch_preserving_time_stretch(value.cpu(), target)
        envelope = torch.ones_like(value)
        fade = min(fade_samples, value.numel() // 4)
        if fade:
            ramp = torch.linspace(0.0, 1.0, fade)
            envelope[:fade] *= ramp
            envelope[-fade:] *= ramp.flip(0)
        end = min(output.numel(), start + value.numel())
        usable = end - start
        output[start:end] += value[:usable] * envelope[:usable]
        weight[start:end] += envelope[:usable]
    active = weight > 1e-6
    output[active] /= weight[active]
    return output.clamp(-1.0, 1.0)


def read_dialogue_contexts(path: str | Path) -> dict[str, np.ndarray]:
    """Read JSONL ``path/context`` records indexed by normalized path and basename."""
    path = Path(path)
    records: dict[str, np.ndarray] = {}
    ambiguous: set[str] = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        record = json.loads(line)
        if not isinstance(record, dict) or "path" not in record or "context" not in record:
            raise ValueError(f"{path}:{line_number} needs path/context")
        if record.get("context_id") != DIALOGUE_CONTEXT_ID:
            raise ValueError(
                f"{path}:{line_number} has an unknown dialogue-context contract"
            )
        value = np.asarray(record["context"], dtype=np.float32)
        if value.shape != (len(DIALOGUE_CONTEXT_NAMES),) or not np.isfinite(value).all():
            raise ValueError(f"{path}:{line_number} has invalid dialogue context")
        key = Path(str(record["path"])).as_posix().casefold()
        if key in records:
            raise ValueError(f"{path}:{line_number} duplicates dialogue path {record['path']!r}")
        records[key] = value
        basename = f"\0basename:{Path(str(record['path'])).name.casefold()}"
        if basename in ambiguous:
            continue
        if basename in records:
            records.pop(basename)
            ambiguous.add(basename)
        else:
            records[basename] = value
    if not records:
        raise ValueError(f"no dialogue contexts in {path}")
    return records


def get_dialogue_context(records: dict[str, np.ndarray], wav_path: str | Path,
                         manifest: str | Path) -> np.ndarray:
    wav_path, manifest = Path(wav_path), Path(manifest)
    candidates = [wav_path.resolve().as_posix().casefold()]
    try:
        candidates.append(wav_path.resolve().relative_to(
            manifest.parent.resolve()).as_posix().casefold())
    except ValueError:
        pass
    candidates.append(f"\0basename:{wav_path.name.casefold()}")
    for key in candidates:
        if key in records:
            return records[key]
    raise KeyError(f"no unique dialogue context for {wav_path}")


def timing_config_dict(cfg: DialogueTimingConfig) -> dict[str, Any]:
    return asdict(cfg)
