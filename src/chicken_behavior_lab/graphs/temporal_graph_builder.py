from __future__ import annotations

import numpy as np

from chicken_behavior_lab.features.temporal_features import TemporalFeatureSequence
from chicken_behavior_lab.graphs.edge_features import EdgeFeatureBuilder
from chicken_behavior_lab.graphs.temporal_skeleton_graph import TemporalSkeletonGraph
from chicken_behavior_lab.skeleton.topology import canonicalize_edge_index


class TemporalSkeletonGraphBuilder:
    """Convert a TemporalFeatureSequence into a canonical temporal skeleton graph."""

    def __init__(self, edge_index: np.ndarray) -> None:
        # Preserve the input dtype; canonicalize_edge_index validates it before casting.
        self.edge_index = np.asarray(edge_index)
        self.edge_feature_builder = EdgeFeatureBuilder()

    def build(self, sequence: TemporalFeatureSequence) -> TemporalSkeletonGraph:
        if not isinstance(sequence, TemporalFeatureSequence):
            raise TypeError("sequence must be a TemporalFeatureSequence.")
        node_features = np.asarray(sequence.features, dtype=np.float32)
        if node_features.ndim != 3:
            raise ValueError("sequence.features must have shape (T, V, F).")
        edge_index = canonicalize_edge_index(
            self.edge_index,
            num_keypoints=sequence.num_keypoints,
            bidirectional=True,
        )
        edge_features = self.edge_feature_builder.build(
            node_features, edge_index, sequence.feature_names
        )
        edge_valid = (
            sequence.keypoint_mask[:, edge_index[0]]
            & sequence.keypoint_mask[:, edge_index[1]]
            & sequence.frame_mask[:, None]
        )
        edge_features[~edge_valid] = 0.0

        graph = TemporalSkeletonGraph(
            node_features=node_features,
            edge_index=edge_index,
            edge_features=edge_features,
            frame_ids=sequence.frame_ids,
            frame_mask=sequence.frame_mask.copy(),
            node_mask=sequence.keypoint_mask.copy(),
            keypoint_types=sequence.keypoint_types,
        )
        graph.validate()
        return graph
