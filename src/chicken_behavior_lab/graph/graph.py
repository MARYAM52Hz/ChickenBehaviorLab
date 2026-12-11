"""
ChickenBehaviorLab Graph Representation
========================================

Core graph data structures for skeleton-based
chicken behavior recognition.

A chicken skeleton is represented as:

    Nodes  -> anatomical keypoints
    Edges  -> anatomical connections

Node features are stored independently from the
graph topology so that the same graph definition
can be used with different feature representations.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from chicken_behavior_lab.core.enums.keypoints import validate_keypoint_order


def _validate_edge_index_dtype(edge_index: np.ndarray) -> None:
    if not np.issubdtype(edge_index.dtype, np.integer):
        raise TypeError("edge_index must use an integer dtype.")


def _validate_finite_features(features: np.ndarray, name: str) -> None:
    if not np.issubdtype(features.dtype, np.number) or np.issubdtype(
        features.dtype, np.complexfloating
    ):
        raise TypeError(f"{name} must use a real numeric dtype.")
    if not np.isfinite(features).all():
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
class SkeletonGraph:
    """
    Graph representation of a single chicken skeleton.

    Parameters
    ----------
    node_features:
        Node feature matrix.

        Shape:
            (V, F)

        where:

            V = number of keypoints
            F = feature dimension

    edge_index:
        Graph connectivity.

        Shape:
            (2, E)

        where:

            E = number of directed edges.

    edge_features:
        Optional edge feature matrix.

        Shape:
            (E, D)

    node_mask:
        Validity mask for nodes.

        Shape:
            (V,)
    """

    node_features: np.ndarray

    edge_index: np.ndarray

    edge_features: np.ndarray | None = None

    node_mask: np.ndarray | None = None

    keypoint_types: tuple | None = None

    feature_names: tuple[str, ...] | None = None

    @property
    def num_nodes(self) -> int:
        """Return the number of nodes."""

        return self.node_features.shape[0]

    @property
    def num_node_features(self) -> int:
        """Return node feature dimension."""

        return self.node_features.shape[1]

    @property
    def num_edges(self) -> int:
        """Return the number of edges."""

        return self.edge_index.shape[1]

    @property
    def edge_feature_dimension(self) -> int:
        """Return edge feature dimension."""

        if self.edge_features is None:
            return 0

        return self.edge_features.shape[1]

    def validate(self) -> None:
        """
        Validate graph dimensions and connectivity.
        """

        # -------------------------------------------------
        # Node features
        # -------------------------------------------------

        if self.node_features.ndim != 2:

            raise ValueError(
                "node_features must have shape "
                "(V, F)."
            )
        if any(size == 0 for size in self.node_features.shape):
            raise ValueError("node_features must have non-zero V and F dimensions.")
        _validate_finite_features(self.node_features, "node_features")

        # -------------------------------------------------
        # Edge index
        # -------------------------------------------------

        if self.edge_index.ndim != 2:

            raise ValueError(
                "edge_index must have shape "
                "(2, E)."
            )

        if self.edge_index.shape[0] != 2:

            raise ValueError(
                "edge_index first dimension "
                "must be 2."
            )
        _validate_edge_index_dtype(self.edge_index)

        # -------------------------------------------------
        # Edge features
        # -------------------------------------------------

        if self.edge_features is not None:

            if self.edge_features.ndim != 2:

                raise ValueError(
                    "edge_features must have "
                    "shape (E, D)."
                )

            if (
                self.edge_features.shape[0]
                != self.num_edges
            ):

                raise ValueError(
                    "Number of edge features "
                    "must equal number of edges."
                )
            _validate_finite_features(self.edge_features, "edge_features")

        if self.keypoint_types is not None:
            normalized_order = tuple(
                item.value if hasattr(item, "value") else item
                for item in self.keypoint_types
            )
            validate_keypoint_order(normalized_order, num_nodes=self.num_nodes)
        if self.feature_names is not None:
            if (
                not isinstance(self.feature_names, (list, tuple))
                or any(not isinstance(name, str) or not name.strip()
                       for name in self.feature_names)
            ):
                raise TypeError("feature_names must contain non-empty strings.")
            if len(set(self.feature_names)) != len(self.feature_names):
                raise ValueError("feature_names must be unique.")
            if len(self.feature_names) != self.num_node_features:
                raise ValueError("feature_names length must match node feature dimension.")

        # -------------------------------------------------
        # Node mask
        # -------------------------------------------------

        if self.node_mask is not None:

            if self.node_mask.shape != (
                self.num_nodes,
            ):

                raise ValueError(
                    "node_mask must have shape "
                    "(V,)."
                )
            _validate_binary_mask(self.node_mask, "node_mask")

        # -------------------------------------------------
        # Edge index range
        # -------------------------------------------------

        if self.num_edges > 0:

            if np.any(
                self.edge_index < 0
            ):

                raise ValueError(
                    "edge_index cannot contain "
                    "negative node indices."
                )

            if np.any(
                self.edge_index
                >= self.num_nodes
            ):

                raise ValueError(
                    "edge_index contains node "
                    "indices outside graph range."
                )


@dataclass(slots=True)
class TemporalSkeletonGraph:
    """
    Temporal sequence of skeleton graphs.

    Parameters
    ----------
    node_features:
        Temporal node feature tensor.

        Shape:
            (T, V, F)

    edge_index:
        Shared spatial graph topology.

        Shape:
            (2, E)

    frame_mask:
        Valid temporal frame mask.

        Shape:
            (T,)

    node_mask:
        Valid node mask.

        Shape:
            (T, V)

    edge_features:
        Optional temporal edge features.

        Shape:
            (T, E, D)
    """

    node_features: np.ndarray

    edge_index: np.ndarray

    frame_mask: np.ndarray | None = None

    node_mask: np.ndarray | None = None

    edge_features: np.ndarray | None = None

    keypoint_types: tuple[str, ...] | None = None

    feature_names: tuple[str, ...] | None = None

    @property
    def temporal_length(self) -> int:
        """Return number of temporal frames."""

        return self.node_features.shape[0]

    @property
    def num_nodes(self) -> int:
        """Return number of skeleton nodes."""

        return self.node_features.shape[1]

    @property
    def num_node_features(self) -> int:
        """Return node feature dimension."""

        return self.node_features.shape[2]

    @property
    def num_edges(self) -> int:
        """Return number of graph edges."""

        return self.edge_index.shape[1]

    @property
    def edge_feature_dimension(self) -> int:
        """Return edge feature dimension."""

        if self.edge_features is None:
            return 0

        return self.edge_features.shape[2]

    def validate(self) -> None:
        """
        Validate temporal graph dimensions.
        """

        # -------------------------------------------------
        # Node features
        # -------------------------------------------------

        if self.node_features.ndim != 3:

            raise ValueError(
                "node_features must have shape "
                "(T, V, F)."
            )
        if any(size == 0 for size in self.node_features.shape):
            raise ValueError("node_features must have non-zero T, V, and F dimensions.")
        _validate_finite_features(self.node_features, "node_features")

        # -------------------------------------------------
        # Edge index
        # -------------------------------------------------

        if self.edge_index.ndim != 2:

            raise ValueError(
                "edge_index must have shape "
                "(2, E)."
            )

        if self.edge_index.shape[0] != 2:

            raise ValueError(
                "edge_index first dimension "
                "must be 2."
            )
        _validate_edge_index_dtype(self.edge_index)

        # -------------------------------------------------
        # Dimensions
        # -------------------------------------------------

        temporal_length = (
            self.node_features.shape[0]
        )

        num_nodes = (
            self.node_features.shape[1]
        )
        if self.keypoint_types is not None:
            validate_keypoint_order(
                tuple(
                    item.value if hasattr(item, "value") else item
                    for item in self.keypoint_types
                ),
                num_nodes=num_nodes,
            )
        if self.feature_names is not None:
            if (
                not isinstance(self.feature_names, (list, tuple))
                or any(not isinstance(name, str) or not name.strip()
                       for name in self.feature_names)
            ):
                raise TypeError("feature_names must contain non-empty strings.")
            if len(set(self.feature_names)) != len(self.feature_names):
                raise ValueError("feature_names must be unique.")
            if len(self.feature_names) != self.node_features.shape[2]:
                raise ValueError("feature_names length must match node feature dimension.")

        # -------------------------------------------------
        # Frame mask
        # -------------------------------------------------

        if self.frame_mask is None:
            self.frame_mask = np.ones((temporal_length,), dtype=bool)
        elif self.frame_mask.shape != (temporal_length,):
            raise ValueError(
                "frame_mask must have shape "
                "(T,)."
            )
        _validate_binary_mask(self.frame_mask, "frame_mask")

        # -------------------------------------------------
        # Node mask
        # -------------------------------------------------

        if self.node_mask is None:
            self.node_mask = np.ones((temporal_length, num_nodes), dtype=bool)
        elif self.node_mask.shape != (temporal_length, num_nodes):
            raise ValueError(
                "node_mask must have shape "
                "(T, V)."
            )
        _validate_binary_mask(self.node_mask, "node_mask")

        # -------------------------------------------------
        # Edge index range
        # -------------------------------------------------

        if self.num_edges > 0:

            if np.any(
                self.edge_index < 0
            ):

                raise ValueError(
                    "edge_index cannot contain "
                    "negative node indices."
                )

            if np.any(
                self.edge_index
                >= num_nodes
            ):

                raise ValueError(
                    "edge_index contains node "
                    "indices outside graph range."
                )

        # -------------------------------------------------
        # Edge features
        # -------------------------------------------------

        if self.edge_features is not None:

            if self.edge_features.ndim != 3:

                raise ValueError(
                    "edge_features must have "
                    "shape (T, E, D)."
                )

            if (
                self.edge_features.shape[0]
                != temporal_length
            ):

                raise ValueError(
                    "edge_features temporal "
                    "dimension must equal T."
                )

            if (
                self.edge_features.shape[1]
                != self.num_edges
            ):

                raise ValueError(
                    "edge_features edge "
                    "dimension must equal E."
                )
            if self.edge_features.shape[2] == 0:
                raise ValueError("edge_features must have a non-zero feature dimension.")
            _validate_finite_features(self.edge_features, "edge_features")
