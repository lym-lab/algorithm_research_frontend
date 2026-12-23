
import json
import numpy as np


def save_metadata(path, metadata):
    """将水印提取辅助参数保存为NPZ文件。"""

    config = {
        "k": int(metadata["k"]),
        "n": int(metadata["n"]),
        "key1": int(metadata["key1"]),
        "key2": int(metadata["key2"]),
        "alpha": float(metadata["alpha"]),

        "audio_length": int(
            metadata["audio_length"]
        ),

        "watermark_shape": list(
            metadata["watermark_shape"]
        ),

        "segments": []
    }

    arrays = {}

    for i, segment in enumerate(
            metadata["segments"]):

        prefix = f"segment_{i}_"

        wm = segment["watermark"]

        segment_config = {
            "alpha": float(segment["alpha"]),

            "audio_mean": float(
                segment["audio_mean"]
            ),

            "s_max": float(segment["s_max"]),

            "rows": int(segment["rows"]),

            "used_length": int(
                segment["used_length"]
            ),

            "segment_length": int(
                segment["segment_length"]
            ),

            "start": int(segment["start"]),
            "end": int(segment["end"]),

            "share_index": int(
                segment["share_index"]
            ),

            "wavelet": segment["wavelet"],

            "watermark_length": int(
                wm["length"]
            ),

            "watermark_shape": list(
                wm["shape"]
            )
        }

        config["segments"].append(
            segment_config
        )

        arrays[prefix + "U"] = wm["U"]

        arrays[prefix + "Vt"] = wm["Vt"]

        arrays[prefix + "a1"] = wm["a1"]

    arrays["config"] = np.array(
        json.dumps(config)
    )

    np.savez_compressed(
        path,
        **arrays
    )


def load_metadata(path):
    """读取NPZ辅助参数，不允许pickle对象。"""

    with np.load(
            path,
            allow_pickle=False) as data:

        config = json.loads(
            data["config"].item()
        )

        metadata = {
            "k": config["k"],
            "n": config["n"],
            "key1": config["key1"],
            "key2": config["key2"],
            "alpha": config["alpha"],

            "audio_length":
                config["audio_length"],

            "watermark_shape": tuple(
                config["watermark_shape"]
            ),

            "segments": []
        }

        for i, segment in enumerate(
                config["segments"]):

            prefix = f"segment_{i}_"

            segment_meta = dict(segment)

            segment_meta["watermark"] = {
                "U": data[prefix + "U"],

                "Vt": data[prefix + "Vt"],

                "a1": data[prefix + "a1"],

                "length": segment[
                    "watermark_length"
                ],

                "shape": tuple(
                    segment["watermark_shape"]
                ),

                "wavelet": segment["wavelet"]
            }

            metadata["segments"].append(
                segment_meta
            )

    return metadata
