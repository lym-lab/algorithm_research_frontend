from __future__ import annotations

from dataclasses import dataclass

from src.content.sensitive_lists import SensitiveLists

FUNCTION_WORDS = {
    "A", "AN", "THE", "AND", "OR", "NOR", "BUT", "SO", "TO", "OF", "IN", "ON",
    "AT", "BY", "FOR", "WITH", "FROM", "AS", "IF", "THAN", "THEN",
    "BE", "BEEN", "BEING", "IS", "ARE", "WAS", "WERE", "AM", "DO", "DOES", "DID",
    "HAVE", "HAS", "HAD", "WILL", "WOULD", "SHALL", "SHOULD", "CAN", "COULD",
    "MIGHT", "MAY", "IT", "ITS", "THIS", "THAT", "THESE", "THOSE",
    "HE", "HIM", "HIS", "SHE", "HER", "HERS", "THEY", "THEM", "THEIR", "THEIRS",
    "WE", "US", "OUR", "OURS", "YOU", "YOUR", "YOURS", "I", "ME", "MY", "MINE",
    "NOT", "NO", "YES", "ALL", "ANY", "SOME", "EACH", "OTHER", "ANOTHER",
    "WHAT", "WHEN", "WHERE", "WHICH", "WHO", "WHOM", "WHOSE", "WHY", "HOW",
    "WHILE", "WITHIN", "UPON",
}


def is_function_word(w: str) -> bool:
    return w.upper().strip(".,!?;:\"'") in FUNCTION_WORDS


@dataclass
class Hit:
    idx: int
    word: str
    t0: float
    t1: float
    sources: tuple[str, ...]


def detect_sensitive(ctc_words: list[tuple[str, float, float]],
                     sl: SensitiveLists | None = None,
                     device: str = "cuda:0", use_ner: bool = True,
                     use_patterns: bool = True,
                     filter_function_words: bool = True) -> list[Hit]:
    sl = sl or SensitiveLists.build()
    n = len(ctc_words)
    hits: dict[int, list[str]] = {}

    parts, offs = [], []
    pos = 0
    for w, _, _ in ctc_words:
        parts.append(w)
        offs.append((pos, pos + len(w)))
        pos += len(w) + 1
    text = " ".join(parts)

    def cover(a: int, b: int, tag: str) -> None:
        for i, (s0, e0) in enumerate(offs):
            if s0 < b and e0 > a:
                hits.setdefault(i, []).append(tag)

    for i, (w, _, _) in enumerate(ctc_words):
        cat = sl.match_word(w)
        if cat:
            hits.setdefault(i, []).append(f"vocab:{cat}")

    if use_patterns:
        for a, b, name in sl.match_pattern(text):
            cover(a, b, f"pattern:{name}")

    if use_ner and text.strip():
        from src.content.ner import extract_entities
        for _ent, lab, a, b in extract_entities(text, device=device):
            cover(a, b, f"ner:{lab}")

    out = []
    for i, srcs in sorted(hits.items()):
        if filter_function_words and is_function_word(ctc_words[i][0]):
            srcs = [s for s in srcs if s.startswith("vocab:")]
        if srcs:
            out.append(Hit(i, ctc_words[i][0], ctc_words[i][1], ctc_words[i][2],
                           tuple(sorted(set(srcs)))))
    return out
