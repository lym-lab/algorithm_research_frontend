from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from IMSToucan.Preprocessing.TextFrontend import ArticulatoryCombinedTextFrontend

TRANSCRIPT_DIR = ROOT / "results" / "transcription"
FALLBACK_SAMPLES = {
    "short_yes": "jɛs.",
    "long_case": "naʊɛvjɪmɪŋfənəʊðætəvəʊentəʊfəʊməʊnəhædtəʊðætəʊdʊskʌɪstfənztəslerəvəʊi wæzhəʊlɪŋkənsɪstəntwɪðɪbəlɪfɪnðədɑːktɹɪnzʌvðəɡɒspəl.",
}
MARKERS = {
    "ˈ", "ː", "ˑ", "̆", "˥", "˦", "˧", "˨", "˩",
    "⭧", "⭨", "⮁", "⮃", " ", "ˈ", "ˌ",
}


def main():
    tf = ArticulatoryCombinedTextFrontend(language="en", add_silence_to_end=True)
    vector = tf.phone_to_vector

    text_files = sorted(TRANSCRIPT_DIR.rglob("text")) if TRANSCRIPT_DIR.exists() else []
    print(f"[SCAN] transcript_files={len(text_files)}")

    unknown_counts = {}
    total_utts = 0
    total_unknown_chars = 0

    def inspect_utt(utt, text):
        nonlocal total_utts, total_unknown_chars
        total_utts += 1

        text = text.replace("ɚ", "ə").replace("ᵻ", "ɨ")
        unknown = [ch for ch in text if ch not in vector and ch not in MARKERS]
        if unknown:
            total_unknown_chars += len(unknown)
            for ch in unknown:
                unknown_counts[ch] = unknown_counts.get(ch, 0) + 1

        vec = tf.string_to_tensor(text, input_phonemes=True)
        active = [int(i) for i in torch.where(vec != 0)[1].unique()] if vec.numel() else []
        print(
            f"  {utt}: phones={len(vec)}, chars={len(text)}, "
            f"unknown={unknown}, active_dims={active}"
        )

    for text_file in text_files:
        print(f"\n[FILE] {text_file.relative_to(ROOT)}")
        for line in text_file.read_text(encoding="utf8").splitlines():
            if not line.strip():
                continue
            parts = line.strip().split(" ", 1)
            utt = parts[0]
            text = parts[1] if len(parts) > 1 else ""
            inspect_utt(utt, text)

    print("\n[FALLBACK SAMPLES]")
    for utt, text in FALLBACK_SAMPLES.items():
        inspect_utt(utt, text)

    print("\n[SUMMARY]")
    print(f"  utterances={total_utts}")
    print(f"  unknown_chars={total_unknown_chars}")
    print(f"  unknown_unique={len(unknown_counts)}")
    for ch, count in sorted(unknown_counts.items(), key=lambda x: (-x[1], x[0])):
        print(f"    {ch!r}: {count}")

    print(f"\n[FRONTEND] feature_dim={len(next(iter(vector.values())))}, phone_count={len(vector)}")


if __name__ == "__main__":
    main()
