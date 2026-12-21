"""Run the A007 classroom demo with the 6,000-step checkpoint."""

from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.io import wavfile

from check_wav_roundtrip import MESSAGE_SIZE, SAMPLE_RATE, SEGMENT_SIZE
from models import NFTAudio


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results" / "a007-pilot6000"
INPUT = ROOT / "datasets" / "ljspeech_subset" / "LJ001-0017.wav"
OUTPUT = RESULTS / "demo_watermarked.wav"


def main():
    started = perf_counter()
    print("AudioQR A007 | live WAV round trip", flush=True)
    print(f"1. Input: {INPUT.name} (held-out speech)", flush=True)
    rate, pcm = wavfile.read(INPUT)
    if rate != SAMPLE_RATE or pcm.dtype != np.int16 or pcm.ndim != 1:
        raise ValueError("Expected mono signed 16-bit PCM sampled at 22,050 Hz")
    num_blocks = pcm.size // SEGMENT_SIZE
    if not num_blocks:
        raise ValueError("The input does not contain a complete model block")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"2. Load the 6,000-step model and embed 50 bits on {device}.", flush=True)
    model = NFTAudio(SEGMENT_SIZE, MESSAGE_SIZE, "noise")
    checkpoint = ROOT / "weights" / "audioqr-6000-inference.pth"
    if not checkpoint.is_file():
        checkpoint = RESULTS / "AS_model.pth"
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    del state
    model.to(device).eval()
    generator = torch.Generator().manual_seed(1234)
    payload = torch.randint(0, 2, (1, MESSAGE_SIZE), generator=generator).to(device)
    marked_pcm = pcm.copy()

    with torch.inference_mode():
        for start in range(0, num_blocks * SEGMENT_SIZE, SEGMENT_SIZE):
            end = start + SEGMENT_SIZE
            audio = torch.from_numpy(pcm[start:end]).to(device).float()[None] / 32768
            marked = model.embed(audio, payload.float())[0, 0]
            marked_pcm[start:end] = (marked * 32768).round().clamp(-32768, 32767).short().cpu().numpy()

        wavfile.write(OUTPUT, rate, marked_pcm)
        print(f"3. Saved {OUTPUT.name}. Read it back and decode its first block.", flush=True)
        _, saved_pcm = wavfile.read(OUTPUT)
        saved = torch.from_numpy(saved_pcm[:SEGMENT_SIZE]).to(device).float()[None, None] / 32768
        scores, _ = model.decoder(saved)
        recovered = (scores.reshape_as(payload) >= 0.5).int()

    expected_bits = "".join(map(str, payload[0].tolist()))
    recovered_bits = "".join(map(str, recovered[0].tolist()))
    different = "".join("^" if a != b else " " for a, b in zip(expected_bits, recovered_bits))
    errors = different.count("^")
    print(f"   Expected  {expected_bits}")
    print(f"   Recovered {recovered_bits}")
    print(f"   Errors    {different}")
    print(f"   First-block BER: {errors}/{MESSAGE_SIZE} = {errors / MESSAGE_SIZE:.1%}")
    print(f"   Model runtime: {perf_counter() - started:.1f} s")


if __name__ == "__main__":
    main()
