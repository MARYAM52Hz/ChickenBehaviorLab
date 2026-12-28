"""Canonical skeleton topology utilities shared by graph representations."""

from __future__ import annotations

import numpy as np


def canonicalize_edge_index(
    edge_index: np.ndarray,
    *,
    num_keypoints: int | None = None,
    bidirectional: bool = True,
) -> np.ndarray:
    """Validate and deduplicate skeleton edges with stable bidirectional ordering.

    Input edges must already have an integer dtype. Values are range-checked
    before conversion to int64 so floats, booleans, and overflowing unsigned
    integers cannot be silently coerced or truncated.

    Input edges are retained in order. When bidirectional is enabled, each
    reverse edge is appended immediately after its forward edge unless it
    already exists in the input. Self-loops are rejected.
    """
    raw_edges = np.asarray(edge_index)
    if raw_edges.ndim != 2 or raw_edges.shape[0] != 2:
        raise ValueError("edge_index must have shape (2, E).")
    if not np.issubdtype(raw_edges.dtype, np.integer):
        raise TypeError("edge_index must use an integer dtype.")
    if raw_edges.size:
        limits = np.iinfo(np.int64)
        if np.any(raw_edges < limits.min) or np.any(raw_edges > limits.max):
            raise ValueError("edge indices must fit in int64.")
        if np.any(raw_edges < 0):
            raise ValueError("edge indices cannot be negative.")
        if num_keypoints is not None and np.any(raw_edges >= num_keypoints):
            raise ValueError("edge index is outside the keypoint range.")

    edges = raw_edges.astype(np.int64, copy=False)
    result: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for source, target in edges.T.tolist():
        if source == target:
            raise ValueError("Skeleton topology cannot contain self-loops.")
        candidates = [(source, target)]
        if bidirectional:
            candidates.append((target, source))
        for edge in candidates:
            if edge not in seen:
                result.append(edge)
                seen.add(edge)

    if not result:
        return np.empty((2, 0), dtype=np.int64)
    return np.asarray(result, dtype=np.int64).T
