from __future__ import annotations

import numpy as np
import torch


def normalize_embeddings(embeddings: np.ndarray | torch.Tensor) -> np.ndarray:
    if isinstance(embeddings, torch.Tensor):
        embeddings = embeddings.detach().cpu().numpy()
    embeddings = np.asarray(embeddings, dtype=np.float64)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    return embeddings / np.clip(norms, 1e-12, None)


def pair_cosine_similarity(
    first: np.ndarray | torch.Tensor,
    second: np.ndarray | torch.Tensor,
) -> np.ndarray:
    first_normalized = normalize_embeddings(first)
    second_normalized = normalize_embeddings(second)
    return np.sum(first_normalized * second_normalized, axis=1)


def top_k_mean_similarity(
    embeddings: np.ndarray | torch.Tensor,
    k: int = 5,
) -> float:
    normalized = normalize_embeddings(embeddings)
    similarity = normalized @ normalized.T
    np.fill_diagonal(similarity, -np.inf)
    k = min(k, similarity.shape[0] - 1)
    top_values = np.partition(similarity, -k, axis=1)[:, -k:]
    return float(np.mean(top_values))


def _rbf_kernel(first: np.ndarray, second: np.ndarray, gamma: float) -> np.ndarray:
    distances = (
        np.sum(first**2, axis=1)[:, None]
        + np.sum(second**2, axis=1)[None, :]
        - 2.0 * (first @ second.T)
    )
    distances = np.clip(distances, 0.0, None)
    return np.exp(-gamma * distances)


def rbf_mmd(
    first: np.ndarray | torch.Tensor,
    second: np.ndarray | torch.Tensor,
) -> float:
    first_normalized = normalize_embeddings(first)
    second_normalized = normalize_embeddings(second)
    combined = np.vstack([first_normalized, second_normalized])
    distances = (
        np.sum(combined**2, axis=1)[:, None]
        + np.sum(combined**2, axis=1)[None, :]
        - 2.0 * (combined @ combined.T)
    )
    positive_distances = distances[distances > 1e-12]
    median_distance = (
        float(np.median(positive_distances))
        if positive_distances.size
        else 1.0
    )
    gamma = 1.0 / max(median_distance, 1e-6)
    k_xx = _rbf_kernel(first_normalized, first_normalized, gamma)
    k_yy = _rbf_kernel(second_normalized, second_normalized, gamma)
    k_xy = _rbf_kernel(first_normalized, second_normalized, gamma)
    return float(k_xx.mean() + k_yy.mean() - 2.0 * k_xy.mean())


def pca_projection(
    embeddings: np.ndarray | torch.Tensor,
    components: int = 2,
) -> np.ndarray:
    values = np.asarray(embeddings, dtype=np.float64)
    values = values - values.mean(axis=0, keepdims=True)
    u, singular_values, _ = np.linalg.svd(values, full_matrices=False)
    components = min(components, u.shape[1])
    return u[:, :components] * singular_values[:components]
