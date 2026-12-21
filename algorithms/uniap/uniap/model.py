"""Explicit contract for a differentiable, externally supplied acoustic model.

TorchScript signature: forward(waves[B,S], lengths[B]) ->
    logits[B,T,C], output_lengths[B]. Model must include its waveform frontend.
The alphabet JSON is an ordered list of C token strings, one blank token "".
This is a framework port interface, NOT a packaged Mozilla DeepSpeech adapter.
"""

import json
from pathlib import Path
import torch


class AcousticModel:
    def __init__(self, model_path, alphabet_path, device="cpu", input_scale="pcm16",
                 backend="torchscript", decoder="greedy", scorer=None, beam_width=500,
                 lm_alpha=0.931289039105002, lm_beta=1.1834137581510284):
        if backend == "deepspeech":
            if input_scale != "pcm16":
                raise ValueError("DeepSpeech port includes PCM16 -> normalized waveform conversion")
            from .deepspeech import DeepSpeech093
            self.module = DeepSpeech093(model_path).to(device).eval()
        else:
            self.module = torch.jit.load(str(model_path), map_location=device).eval()
        for parameter in self.module.parameters():
            parameter.requires_grad_(False)
        self.tokens = json.loads(Path(alphabet_path).read_text())
        if (not isinstance(self.tokens, list) or len(self.tokens) < 2 or
                any(not isinstance(t, str) for t in self.tokens) or
                len(set(self.tokens)) != len(self.tokens) or self.tokens.count("") != 1 or
                any(len(t) > 1 for t in self.tokens)):
            raise ValueError("alphabet must be unique single characters plus one empty blank token")
        if input_scale not in ("pcm16", "normalized"):
            raise ValueError("input_scale must be pcm16 or normalized")
        self.blank = self.tokens.index("")
        self.vocabulary = {c: i for i, c in enumerate(self.tokens) if c}
        self.input_scale = input_scale
        self.criterion = torch.nn.CTCLoss(blank=self.blank, reduction="none", zero_infinity=False)
        self.decoder = decoder
        self.scorer = None
        self.beam_width = beam_width
        if decoder in ("beam", "tf-beam") and self.blank != len(self.tokens) - 1:
            raise ValueError("beam decoder requires last-class blank")
        if decoder == "tf-beam" and scorer:
            raise ValueError("tf-beam has no external language model; use Mozilla beam for a scorer")
        if decoder == "beam":
            if self.blank != len(self.tokens) - 1:
                raise ValueError("Mozilla beam decoder requires last-class blank")
            from ds_ctcdecoder import Alphabet, Scorer, ctc_beam_search_decoder
            import tempfile
            # Native decoder consumes Mozilla's line-based alphabet, not JSON.
            with tempfile.NamedTemporaryFile(mode="w", suffix=".txt") as handle:
                handle.write("\n".join(t for t in self.tokens if t) + "\n")
                handle.flush()
                self.native_alphabet = Alphabet(handle.name)
            if scorer:
                self.scorer = Scorer(lm_alpha, lm_beta, str(scorer), self.native_alphabet)
            self.beam_decode = ctc_beam_search_decoder
        elif scorer:
            raise ValueError("--scorer requires --decoder beam")

    def forward(self, waves, lengths):
        inputs = waves / 32768.0 if self.input_scale == "normalized" else waves
        logits, output_lengths = self.module(inputs, lengths)
        if (logits.ndim != 3 or logits.shape[0] != waves.shape[0] or
                logits.shape[2] != len(self.tokens) or output_lengths.shape != lengths.shape or
                output_lengths.dtype not in (torch.int32, torch.int64) or
                bool((output_lengths <= 0).any()) or bool((output_lengths > logits.shape[1]).any())):
            raise ValueError("acoustic model returned invalid logits or lengths")
        return logits, output_lengths

    def losses(self, waves, lengths, texts):
        encoded = []
        for text in texts:
            try:
                encoded.append([self.vocabulary[c] for c in text])
            except KeyError as exc:
                raise ValueError(f"unrecognized transcript character {exc}; normalize explicitly") from exc
        logits, output_lengths = self.forward(waves, lengths)
        if self.decoder == "tf-beam":
            import tensorflow as tf
            decoded, _ = tf.nn.ctc_beam_search_decoder(
                tf.convert_to_tensor(logits.transpose(0, 1).cpu().numpy()),
                tf.convert_to_tensor(output_lengths.int().cpu().numpy()), beam_width=self.beam_width)
            sparse = decoded[0]
            results = [[] for _ in range(len(waves))]
            for (batch, _), token in zip(sparse.indices.numpy(), sparse.values.numpy()):
                results[batch].append(self.tokens[token])
            return ["".join(row) for row in results]
        targets = torch.tensor([c for text in encoded for c in text], dtype=torch.long, device=waves.device)
        target_lengths = torch.tensor([len(t) for t in encoded], dtype=torch.long, device=waves.device)
        return self.criterion(logits.log_softmax(-1).transpose(0, 1), targets, output_lengths, target_lengths)

    @torch.no_grad()
    def transcribe(self, waves, lengths):
        logits, output_lengths = self.forward(waves, lengths)
        if self.decoder == "beam":
            probs = logits.softmax(-1).cpu().numpy()
            return [self.beam_decode(p[:n], self.native_alphabet, self.beam_width,
                                     scorer=self.scorer)[0][1]
                    for p, n in zip(probs, output_lengths.cpu().tolist())]
        sequences = logits.argmax(-1).cpu().tolist()
        results = []
        for sequence, length in zip(sequences, output_lengths.cpu().tolist()):
            previous, text = None, []
            for token in sequence[:length]:
                if token != previous and token != self.blank:
                    text.append(self.tokens[token])
                previous = token
            results.append("".join(text))
        return results


def add_model_arguments(parser):
    parser.add_argument("--backend", choices=["torchscript", "deepspeech"], default="torchscript")
    parser.add_argument("--decoder", choices=["greedy", "tf-beam", "beam"], default="greedy")
    parser.add_argument("--scorer", type=Path)
    parser.add_argument("--beam-width", type=int, default=500)
    parser.add_argument("--lm-alpha", type=float, default=0.931289039105002)
    parser.add_argument("--lm-beta", type=float, default=1.1834137581510284)


def model_from_args(args):
    return AcousticModel(args.model, args.alphabet, args.device, args.input_scale,
                         args.backend, args.decoder, args.scorer, args.beam_width,
                         args.lm_alpha, args.lm_beta)
