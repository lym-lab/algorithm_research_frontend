import json
from pathlib import Path

import numpy as np


def unit(x):
    x = np.asarray(x, dtype=np.float64)
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.isfinite(norm).all() or np.any(norm < 1e-10):
        raise ValueError("声纹向量无效")
    return x / norm


class JointSelector:
    """一个实例对应同一说话人的一段连续发布记录。"""

    def __init__(self, config):
        self.config = config
        self.reset()

    @classmethod
    def frozen(cls):
        path = Path(__file__).resolve().parents[2] / "configs/joint.json"
        return cls(json.loads(path.read_text(encoding="utf-8")))

    def reset(self):
        self.history = {}
        self.count = 0

    def select(self, features):
        costs = np.zeros((3, 6))
        pending = {}
        penalty = np.array([0, 0, 0.35, 0.35, 1, 1])
        for kind in ("nt", "ecapa"):
            cal = self.config["calibration"][kind]
            center = np.asarray(cal["center"])
            vectors = unit(features[kind])
            if vectors.shape != (7, center.size):
                raise ValueError(f"{kind} 需要一条原声与六条候选声纹")
            x, y = vectors[0], vectors[1:]
            raw, released, energy = self.history.get(kind, (0.0, 0.0, 0.0))
            raw = raw + x
            offered = y + released

            def dot(a, b):
                return np.einsum("d,kd->k", a - center, b) / cal["scale"]

            current = dot(x, y)
            pooled = dot(unit(raw), unit(offered))
            squares = energy + dot(unit(raw), y) ** 2
            pending[kind] = raw, offered, squares
            for i, name in enumerate(("panel", "risk", "track")):
                c = self.config[name]
                weight = c["alpha"] if kind == "ecapa" else 1 - c["alpha"]
                term = abs(current - c["bias"])
                if name == "track":
                    term = abs(pooled - c["bias"]) + c["instant"] * term
                    if self.count:
                        term += c["spread"] * np.maximum(
                            0.65 - np.sqrt(squares / (self.count + 1)), 0
                        )
                costs[i] += weight * term
        A, B, C = costs
        B += self.config["risk"]["guard"] * penalty
        C += self.config["track"]["guard"] * penalty
        first, other = int(C.argmin()), int(B.argmin())
        selected = (
            other if C[other] <= C[first] + 0.10 and A[other] < A[first] else first
        )
        # 历史只累积已选语音，其他五个候选不参与下一句评分。
        self.history = {
            k: (x, y[selected], sq[selected]) for k, (x, y, sq) in pending.items()
        }
        self.count += 1
        return dict(
            selected=selected,
            first=first,
            alternative=other,
            A=A.tolist(),
            B=B.tolist(),
            C=C.tolist(),
        )
