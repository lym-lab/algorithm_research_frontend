"""Evaluate KeyBERT cosine ranking with a local MiniLM ONNX encoder."""

import argparse
import csv
from hashlib import file_digest
from importlib.metadata import version
import json
from pathlib import Path

import re

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from evaluate_asr import tokens
from evaluate_mfa import _word_timestamps
from evaluate_paper_components import EVALUATION, fixtures
from locate_phrase import match_span


TOP_N = 5
CANDIDATE_TOKEN = re.compile(r"(?u)\b\w\w+\b")


def _candidates(text):
    # Match CountVectorizer's default tokens, using the experiment's (1, 2) range.
    words = CANDIDATE_TOKEN.findall(text.lower())
    bigrams = [first + " " + second for first, second in zip(words, words[1:])]
    return sorted(set(words + bigrams))


def _embeddings(texts, model_dir):
    settings = json.loads((model_dir / "sentence_bert_config.json").read_text(encoding="utf-8"))
    pool = json.loads((model_dir / "1_Pooling" / "config.json").read_text(encoding="utf-8"))
    if not pool.get("pooling_mode_mean_tokens") or any(
            enabled for key, enabled in pool.items() if key.startswith("pooling_mode_")
            and key != "pooling_mode_mean_tokens"):
        raise ValueError("This experiment expects the default MiniLM mean-pooling configuration")
    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=settings["max_seq_length"])
    tokenizer.enable_padding(pad_id=tokenizer.token_to_id("[PAD]"), pad_token="[PAD]")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(model_dir / "model.onnx"), options, providers=["CPUExecutionProvider"])
    vectors = []
    for offset in range(0, len(texts), 32):
        encodings = tokenizer.encode_batch(texts[offset:offset + 32])
        mask = np.asarray([item.attention_mask for item in encodings], dtype=np.int64)
        available = {"input_ids": np.asarray([item.ids for item in encodings], dtype=np.int64),
                     "attention_mask": mask,
                     "token_type_ids": np.asarray([item.type_ids for item in encodings], dtype=np.int64)}
        inputs = {field.name: available[field.name] for field in session.get_inputs()}
        hidden, = session.run(["last_hidden_state"], inputs)
        pooled = np.sum(hidden * mask[:, :, None], axis=1) / mask.sum(axis=1, keepdims=True)
        vectors.extend(pooled / np.linalg.norm(pooled, axis=1, keepdims=True))
    return np.stack(vectors)


def _rank(transcripts, model_dir):
    candidates = [_candidates(text) for text in transcripts]
    vocabulary = sorted({phrase for phrases in candidates for phrase in phrases})
    indices = {phrase: index for index, phrase in enumerate(vocabulary)}
    vectors = _embeddings(transcripts + vocabulary, model_dir)
    sentence_vectors, phrase_vectors = vectors[:len(transcripts)], vectors[len(transcripts):]
    for sentence_vector, phrases in zip(sentence_vectors, candidates, strict=True):
        scores = phrase_vectors[[indices[phrase] for phrase in phrases]] @ sentence_vector
        yield [(phrases[i], round(float(scores[i]), 4)) for i in scores.argsort()[-TOP_N:][::-1]]


def evaluate(model_dir, alignments, output, heldout_manifest=None):
    if heldout_manifest is None:
        corpus = fixtures()
    else:
        from evaluate_heldout import samples as heldout_samples

        corpus = heldout_samples(heldout_manifest)
    samples = [(cohort, case) for cohort, case, _ in corpus]
    transcripts = [case["reference"] for _, case in samples]
    predictions = _rank(transcripts, model_dir)
    exports = {path.stem: path for path in alignments.rglob("*.json")}
    rows = []
    for (cohort, case), keywords in zip(samples, predictions, strict=True):
        target = tokens(case["phrase"])
        rank = next((i for i, (phrase, _) in enumerate(keywords, start=1) if tokens(phrase) == target), None)
        top_phrase, top_score = keywords[0]
        alignment = exports.get(case["id"])
        span = (match_span(_word_timestamps(alignment, tokens), top_phrase)
                if alignment else {"status": "no_export"})
        rows.append({"cohort": cohort, "id": case["id"], "labeled_phrase": case["phrase"],
                     "exact_phrase_rank": rank, "top_suggestion": top_phrase, "top_score": top_score,
                     "top_alignment_status": span["status"], "top_start_s": span.get("start"),
                     "top_end_s": span.get("end"), "ranked_candidates": json.dumps(keywords)})
    with (model_dir / "model.onnx").open("rb") as stream:
        model_hash = file_digest(stream, "sha256").hexdigest()
    summary = {"keyword_method": "KeyBERT-style cosine ranking, independent implementation",
               "onnxruntime_version": version("onnxruntime"), "device": "CPU", "embedding_model": model_dir.name,
               "revision": (model_dir / "REVISION").read_text(encoding="ascii").strip(),
               "model_sha256": model_hash, "input": "reference transcripts", "candidate_ngrams": [1, 2],
               "stop_words": None, "cohorts": {}}
    for cohort in dict.fromkeys(row["cohort"] for row in rows):
        group = [row for row in rows if row["cohort"] == cohort]
        ranks = [row["exact_phrase_rank"] for row in group if row["exact_phrase_rank"] is not None]
        summary["cohorts"][cohort] = {"samples": len(group), "exact_top_1": ranks.count(1),
                                       "exact_top_3": sum(rank <= 3 for rank in ranks), "exact_top_5": len(ranks),
                                       "top_suggestion_mfa_located": sum(row["top_alignment_status"] == "located"
                                                                          for row in group)}
    output.mkdir(parents=True, exist_ok=True)
    with (output / "cases.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("alignments", type=Path)
    parser.add_argument("--heldout-manifest", type=Path)
    parser.add_argument("--output", type=Path, default=EVALUATION / "keybert_results")
    args = parser.parse_args()
    evaluate(args.model, args.alignments, args.output, args.heldout_manifest)
