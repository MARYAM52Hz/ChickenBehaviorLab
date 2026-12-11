from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from chicken_behavior_lab.core.enums.keypoints import KeypointType, validate_keypoint_order


def _validate_real_finite_array(values: np.ndarray, name: str) -> None:
    if (
        not np.issubdtype(values.dtype, np.number)
        or np.issubdtype(values.dtype, np.complexfloating)
    ):
        raise TypeError(f"{name} must use a real numeric dtype.")
    if not np.isfinite(values).all():
        raise ValueError(f"{name} must contain only finite values.")


def _validate_binary_mask(mask: np.ndarray, name: str) -> None:
    if mask.dtype == np.bool_:
        return
    if (
        not np.issubdtype(mask.dtype, np.number)
        or np.issubdtype(mask.dtype, np.complexfloating)
    ):
        raise TypeError(f"{name} must use boolean or real numeric values.")
    if not np.isfinite(mask).all() or not np.isin(mask, (0, 1)).all():
        raise ValueError(f"{name} must contain only boolean or 0/1 values.")


@dataclass(slots=True)
class TemporalSkeletonGraph:
    """Temporal skeleton graph with explicit frame and node validity masks."""

    node_features: np.ndarray
    edge_index: np.ndarray
    edge_features: np.ndarray
    frame_ids: tuple[str, ...]
    frame_mask: np.ndarray | None = None
    node_mask: np.ndarray | None = None
    keypoint_types: tuple[KeypointType, ...] | None = None
    feature_names: tuple[str, ...] | None = None

    def validate(self) -> None:
        if self.node_features.ndim != 3:
            raise ValueError("node_features must have shape (T, V, F).")
        if any(size == 0 for size in self.node_features.shape):
            raise ValueError("node_features must have non-zero T, V, and F dimensions.")
        _validate_real_finite_array(self.node_features, "node_features")

        if self.edge_index.ndim != 2 or self.edge_index.shape[0] != 2:
            raise ValueError("edge_index must have shape (2, E).")
        if not np.issubdtype(self.edge_index.dtype, np.integer):
            raise TypeError("edge_index must use an integer dtype.")

        if self.edge_features.ndim != 3:
            raise ValueError("edge_features must have shape (T, E, D).")
        if self.edge_features.shape[2] == 0:
            raise ValueError("edge_features must have a non-zero feature dimension.")
        _validate_real_finite_array(self.edge_features, "edge_features")

        num_frames, num_nodes, _ = self.node_features.shape
        num_edges = self.edge_index.shape[1]
        if self.edge_features.shape[:2] != (num_frames, num_edges):
            raise ValueError("edge_features must have shape (T, E, D).")
        if len(self.frame_ids) != num_frames:
            raise ValueError("frame_ids length must match the number of frames.")
        if any(not isinstance(frame_id, str) for frame_id in self.frame_ids):
            raise TypeError("frame_ids must contain strings.")

        if self.frame_mask is None:
            self.frame_mask = np.ones((num_frames,), dtype=bool)
        elif self.frame_mask.shape != (num_frames,):
            raise ValueError("frame_mask must have shape (T,).")
        _validate_binary_mask(self.frame_mask, "frame_mask")

        if self.node_mask is None:
            self.node_mask = np.ones((num_frames, num_nodes), dtype=bool)
        elif self.node_mask.shape != (num_frames, num_nodes):
            raise ValueError("node_mask must have shape (T, V).")
        _validate_binary_mask(self.node_mask, "node_mask")

        if self.keypoint_types is not None:
            validate_keypoint_order(
                tuple(
                    item.value if isinstance(item, KeypointType) else item
                    for item in self.keypoint_types
                ),
                num_nodes=num_nodes,
            )
        if self.feature_names is not None:
            if (
                not isinstance(self.feature_names, (list, tuple))
                or any(not isinstance(name, str) or not name.strip() for name in self.feature_names)
            ):
                raise TypeError("feature_names must contain non-empty strings.")
            if len(set(self.feature_names)) != len(self.feature_names):
                raise ValueError("feature_names must be unique.")
            if len(self.feature_names) != self.node_features.shape[2]:
                raise ValueError("feature_names length must match node feature dimension.")

        if num_edges and (
            np.any(self.edge_index < 0) or np.any(self.edge_index >= num_nodes)
        ):
            raise ValueError("edge_index contains an invalid node.")

    @property
    def num_frames(self) -> int:
        return self.node_features.shape[0]

    @property
    def num_nodes(self) -> int:
        return self.node_features.shape[1]

    @property
    def num_edges(self) -> int:
        return self.edge_index.shape[1]
