"""A120 equations (1)-(5): covariance eigenbasis, raw-vector projection and removal."""
import numpy as np


def fit_space(embeddings):
    x = np.asarray(embeddings, dtype=np.float64)
    if x.ndim != 2 or len(x) < x.shape[1] + 1 or not np.isfinite(x).all():
        raise ValueError("Need more finite observations than embedding dimensions")
    covariance = np.cov(x, rowvar=False, ddof=1)
    values, basis = np.linalg.eigh(covariance)
    order = np.argsort(values)[::-1]
    values, basis = values[order], basis[:, order]
    return values, basis, covariance, x.mean(axis=0)


def removed_indices(dimension, specification):
    if specification is None:
        return np.empty(0, dtype=np.int64)
    initial, count, direction = specification
    if direction not in ("+", "-") or count < 0:
        raise ValueError("Invalid subspace direction or size")
    first = initial - 1 if direction == "+" else initial - count
    stop = first + count
    if first < 0 or stop > dimension:
        raise ValueError("Subspace indices exceed the eigenbasis")
    return np.arange(first, stop)


def remove_subspace(embedding, basis, specification):
    x = np.asarray(embedding, dtype=np.float64)
    basis = np.asarray(basis, dtype=np.float64)
    if x.shape[-1] != basis.shape[0] or basis.shape[0] != basis.shape[1]:
        raise ValueError("Embedding and square eigenbasis dimensions differ")
    coefficients = x @ basis
    coefficients[..., removed_indices(basis.shape[0], specification)] = 0
    return coefficients @ basis.T


if __name__ == "__main__":
    basis = np.array([[1, 1], [1, -1]], dtype=float) / np.sqrt(2)
    np.testing.assert_allclose(remove_subspace([3, 1], basis, [2, 1, "-"]), [2, 2])
    assert removed_indices(256, [200, 45, "-"]).tolist() == list(range(155, 200))
    np.testing.assert_allclose(remove_subspace([3, 1], basis, None), [3, 1])
    print("Projection example, no-op round trip and paper mask passed.")
