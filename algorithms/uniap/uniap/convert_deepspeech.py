"""Export genuine Mozilla TF checkpoint tensors for the differentiable port.

Run in an environment with TensorFlow (CPU is sufficient). No torch import.
TF2's checkpoint reader is sufficient; this does NOT convert trained weights
into a different model. The exact paper's checkpoint version is unspecified.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def export(checkpoint, output):
    import tensorflow as tf
    checkpoint = Path(checkpoint)
    if checkpoint.is_dir():
        # Resolve relative state paths against the extracted directory rather
        # than retaining the absolute training paths in upstream archives.
        candidates = sorted(checkpoint.rglob("*.index"))
        prefixes = []
        for filename in ("best_dev_checkpoint", "checkpoint"):
            for parent in sorted({path.parent for path in candidates}):
                state = tf.train.get_checkpoint_state(str(parent), latest_filename=filename)
                if state:
                    candidate = parent / Path(state.model_checkpoint_path).name
                    if Path(str(candidate) + ".index").exists():
                        prefixes.append(candidate)
            if prefixes:
                break
        if len(set(prefixes)) == 1:
            prefix = prefixes[0]
        elif not prefixes and len(candidates) == 1:
            prefix = Path(str(candidates[0])[:-6])
        else:
            raise ValueError("pass an explicit checkpoint prefix; ambiguous/missing checkpoint")
    else:
        prefix = checkpoint
    reader = tf.train.load_checkpoint(str(prefix))
    available = reader.get_variable_to_shape_map()
    arrays, names = {}, {}
    for layer in ("layer_1", "layer_2", "layer_3", "layer_5", "layer_6"):
        for suffix in ("weights", "bias"):
            key = layer + "/" + suffix
            if key not in available:
                raise ValueError("missing {}: incompatible checkpoint, not a standard 0.9.3 export".format(key))
            names[key] = key
    for suffix in ("kernel", "bias"):
        candidates = [key for key in available if key.endswith("cudnn_compatible_lstm_cell/" + suffix)]
        if len(candidates) != 1:
            raise ValueError("expected one CPU-compatible LSTM {}; convert opaque CuDNN checkpoints with upstream first".format(suffix))
        names["lstm/" + suffix] = candidates[0]
    for target, source in names.items():
        arrays[target] = reader.get_tensor(source).astype(np.float32)
    metadata = {"architecture": "mozilla-deepspeech-0.9.3", "checkpoint_prefix": prefix.name,
                "tensorflow_version": tf.__version__, "tensors": {}, "source_files": {}}
    for key, value in arrays.items():
        metadata["tensors"][key] = {"source": names[key], "shape": list(value.shape),
                                    "sha256": hashlib.sha256(value.tobytes()).hexdigest()}
    for path in sorted(prefix.parent.glob(prefix.name + ".*")):
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        metadata["source_files"][path.name] = digest.hexdigest()
    arrays["__metadata__"] = np.array(json.dumps(metadata))
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as handle:
        np.savez(handle, **arrays)
    print(json.dumps(metadata, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    export(args.checkpoint, args.output)


if __name__ == "__main__":
    main()
