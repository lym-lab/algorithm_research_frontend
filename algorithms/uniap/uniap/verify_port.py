"""Compare port MFCCs/logits to native TensorFlow ops using identical weights.

Requires TensorFlow AND CPU PyTorch, ideally in the conversion environment.
This checks numeric conversion, not that the chosen checkpoint is the paper's.
"""
import argparse
import json
from pathlib import Path
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--wav", type=Path, help="real audio; otherwise a deterministic numeric test signal")
    args = p.parse_args()
    import tensorflow as tf
    import torch
    from .deepspeech import DeepSpeech093
    from .protocol import file_hash
    from .data import read_wave
    model = DeepSpeech093(args.model).eval()
    pcm = read_wave(args.wav).numpy() if args.wav else np.random.RandomState(17).normal(0, 500, 16000).astype("float32")
    with torch.no_grad():
        torch_mfcc = model.frontend.mfcc(torch.from_numpy(pcm)).numpy()
        torch_logits = model(torch.from_numpy(pcm)[None], torch.tensor([len(pcm)]))[0][0].numpy()
    archive = np.load(str(args.model), allow_pickle=False)
    with tf.Graph().as_default() as graph:
        # Native kernels provide an independent reference for the unusual MFCC.
        spectrum = tf.raw_ops.AudioSpectrogram(input=tf.constant(pcm[:, None] / 32768.), window_size=512,
                                               stride=320, magnitude_squared=True)
        mfcc = tf.raw_ops.Mfcc(spectrogram=spectrum, sample_rate=16000,
                               upper_frequency_limit=8000., lower_frequency_limit=20.,
                               filterbank_channel_count=40, dct_coefficient_count=26)[0]
        padded = tf.pad(mfcc, [[9, 9], [0, 0]])
        context = tf.signal.frame(padded, 19, 1, axis=0)
        x = tf.reshape(context, [-1, 494])
        for name in ("layer_1", "layer_2", "layer_3"):
            x = tf.minimum(tf.nn.relu(tf.matmul(x, archive[name + "/weights"]) + archive[name + "/bias"]), 20.)
        hidden = len(archive["lstm/bias"]) // 4
        zero = tf.zeros([1, hidden])
        rnn = tf.raw_ops.BlockLSTM(seq_len_max=tf.cast(tf.shape(x)[0], tf.int64), x=x[:, None],
                                   cs_prev=zero, h_prev=zero, w=tf.constant(archive["lstm/kernel"]),
                                   wci=tf.zeros([hidden]), wcf=tf.zeros([hidden]), wco=tf.zeros([hidden]),
                                   b=tf.constant(archive["lstm/bias"]), forget_bias=0.,
                                   cell_clip=-1., use_peephole=False)
        x = rnn.h[:, 0]
        x = tf.minimum(tf.nn.relu(tf.matmul(x, archive["layer_5/weights"]) + archive["layer_5/bias"]), 20.)
        logits = tf.matmul(x, archive["layer_6/weights"]) + archive["layer_6/bias"]
        with tf.compat.v1.Session(graph=graph, config=tf.compat.v1.ConfigProto(device_count={"GPU": 0})) as session:
            native_mfcc, native_logits = session.run([mfcc, logits])
    feature_ok = np.allclose(torch_mfcc, native_mfcc, rtol=2e-4, atol=2e-4)
    logits_ok = np.allclose(torch_logits, native_logits, rtol=2e-3, atol=2e-3)
    report = {"passed": bool(feature_ok and logits_ok), "model_sha256": file_hash(args.model),
              "tensorflow_version": tf.__version__, "torch_version": str(torch.__version__),
              "mfcc_max_abs": float(np.max(np.abs(torch_mfcc - native_mfcc))),
              "logits_max_abs": float(np.max(np.abs(torch_logits - native_logits))),
              "reference": "native TF AudioSpectrogram/Mfcc/BlockLSTM, same checkpoint tensors",
              "wav_sha256": file_hash(args.wav) if args.wav else None}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise SystemExit("port parity failed; do not run the main experiment")


if __name__ == "__main__":
    main()
