"""Tests for temporal graph construction and the shared edge contract."""

import numpy as np

from chicken_behavior_lab.features.temporal_features import TemporalFeatureSequence
from chicken_behavior_lab.graph.graph import SkeletonGraph, TemporalSkeletonGraph
from chicken_behavior_lab.graph.construction import SkeletonGraphBuilder


def create_sequence():
    return TemporalFeatureSequence(
        features=np.zeros((4, 3, 7), dtype=np.float32),
        frame_mask=np.ones(4, dtype=bool),
        keypoint_mask=np.ones((4, 3), dtype=bool),
        frame_ids=("0", "1", "2", "3"),
    )


def test_edge_index_is_undirected():
    edge_index = SkeletonGraphBuilder([(0, 1), (1, 2)]).build_edge_index()
    expected = np.array([[0, 1, 1, 2], [1, 0, 2, 1]], dtype=np.int64)
    assert np.array_equal(edge_index, expected)


def test_temporal_graph_shape():
    graph = SkeletonGraphBuilder([(0, 1), (1, 2)]).build(create_sequence())
    assert graph.node_features.shape == (4, 3, 7)
    assert graph.edge_index.shape == (2, 4)


def test_combined_edge_features_are_attached():
    sequence = create_sequence()
    sequence.features[0, 0, 0:2] = [0.0, 0.0]
    sequence.features[0, 1, 0:2] = [3.0, 4.0]
    graph = SkeletonGraphBuilder([(0, 1)]).build(sequence)
    assert graph.edge_features.shape == (4, 2, 9)
    np.testing.assert_allclose(
        graph.edge_features[0, 0],
        [3.0, 4.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    )
    np.testing.assert_allclose(
        graph.edge_features[0, 1],
        [-3.0, -4.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    )


def test_invalid_edges_are_zeroed_and_masks_preserved():
    sequence = create_sequence()
    sequence.frame_mask[0] = False
    sequence.keypoint_mask[1, 2] = False
    graph = SkeletonGraphBuilder([(0, 1), (1, 2)]).build(sequence)
    assert not graph.frame_mask[0]
    assert not graph.node_mask[1, 2]
    invalid = ~(
        graph.frame_mask[:, None]
        & graph.node_mask[:, graph.edge_index[0]]
        & graph.node_mask[:, graph.edge_index[1]]
    )
    assert np.allclose(graph.edge_features[invalid], 0.0)


def test_graph_validation_and_combined_edge_dimension():
    graph = SkeletonGraph(
        node_features=np.zeros((3, 7), dtype=np.float32),
        edge_index=np.array([[0, 1], [1, 2]], dtype=np.int64),
    )
    graph.validate()
    assert graph.num_nodes == 3
    assert graph.num_edges == 2

    temporal = SkeletonGraphBuilder([(0, 1), (1, 2)]).build(create_sequence())
    temporal.validate()
    assert isinstance(temporal, TemporalSkeletonGraph)
    assert temporal.temporal_length == 4
    assert temporal.num_nodes == 3
    assert temporal.num_edges == 4
    assert temporal.edge_feature_dimension == 9



def test_temporal_graph_rejects_non_integer_edge_index_before_downstream_cast():
    graph = TemporalSkeletonGraph(
        node_features=np.zeros((2, 3, 4), dtype=np.float32),
        edge_index=np.asarray([[0.0, 1.5], [1.0, 2.0]], dtype=np.float64),
    )
    import pytest
    with pytest.raises(TypeError, match="integer dtype"):
        graph.validate()


def test_temporal_graph_rejects_non_binary_masks():
    import pytest
    graph = TemporalSkeletonGraph(
        node_features=np.zeros((2, 3, 4), dtype=np.float32),
        edge_index=np.empty((2, 0), dtype=np.int64),
        frame_mask=np.asarray([1, 2], dtype=np.int64),
    )
    with pytest.raises(ValueError, match="frame_mask must contain only"):
        graph.validate()


def test_temporal_graph_rejects_complex_node_masks():
    import pytest
    graph = TemporalSkeletonGraph(
        node_features=np.zeros((2, 3, 4), dtype=np.float32),
        edge_index=np.empty((2, 0), dtype=np.int64),
        node_mask=np.ones((2, 3), dtype=np.complex64),
    )
    with pytest.raises(TypeError, match="node_mask must use boolean or real"):
        graph.validate()


def test_temporal_graph_rejects_empty_feature_dimensions():
    import pytest
    graph = TemporalSkeletonGraph(
        node_features=np.zeros((2, 3, 0), dtype=np.float32),
        edge_index=np.empty((2, 0), dtype=np.int64),
    )
    with pytest.raises(ValueError, match="non-zero T, V, and F"):
        graph.validate()


def test_legacy_skeleton_graph_rejects_non_integer_edge_index():
    import pytest
    graph = SkeletonGraph(
        node_features=np.zeros((3, 4), dtype=np.float32),
        edge_index=np.asarray([[0.0], [1.5]], dtype=np.float32),
    )
    with pytest.raises(TypeError, match="integer dtype"):
        graph.validate()


def test_temporal_graph_rejects_non_finite_node_features():
    import pytest
    nodes = np.zeros((2, 3, 4), dtype=np.float32)
    nodes[0, 1, 2] = np.nan
    graph = TemporalSkeletonGraph(
        node_features=nodes,
        edge_index=np.empty((2, 0), dtype=np.int64),
    )
    with pytest.raises(ValueError, match="node_features must contain only finite"):
        graph.validate()


def test_temporal_graph_rejects_non_finite_edge_features():
    import pytest
    edges = np.asarray([[0, 1], [1, 0]], dtype=np.int64)
    attrs = np.zeros((2, 2, 3), dtype=np.float32)
    attrs[1, 0, 1] = np.inf
    graph = TemporalSkeletonGraph(
        node_features=np.zeros((2, 2, 4), dtype=np.float32),
        edge_index=edges,
        edge_features=attrs,
    )
    with pytest.raises(ValueError, match="edge_features must contain only finite"):
        graph.validate()


def test_legacy_graph_rejects_non_finite_node_features():
    import pytest
    nodes = np.zeros((3, 4), dtype=np.float32)
    nodes[1, 0] = np.inf
    graph = SkeletonGraph(
        node_features=nodes,
        edge_index=np.empty((2, 0), dtype=np.int64),
    )
    with pytest.raises(ValueError, match="node_features must contain only finite"):
        graph.validate()


def test_canonical_cbas_topology_builds_all_combined_edge_features():
    from chicken_behavior_lab.core.enums.keypoints import KeypointType
    from chicken_behavior_lab.skeleton.base import CBAS_SKELETON_CONNECTIONS

    keypoints = tuple(KeypointType)
    keypoint_to_index = {
        keypoint: index for index, keypoint in enumerate(keypoints)
    }
    connections = [
        (keypoint_to_index[source], keypoint_to_index[target])
        for source, target in CBAS_SKELETON_CONNECTIONS
    ]

    assert len(keypoints) == 13
    assert len(connections) == 12

    features = np.zeros((4, len(keypoints), 7), dtype=np.float32)
    node_indices = np.arange(len(keypoints), dtype=np.float32)
    features[:, :, 0] = node_indices
    features[:, :, 1] = 2.0 * node_indices
    features[:, :, 2] = 3.0 * node_indices
    features[:, :, 3] = 4.0 * node_indices
    features[:, :, 4] = 5.0 * node_indices
    features[:, :, 5] = 6.0 * node_indices
    features[:, :, 6] = node_indices / 12.0

    sequence = TemporalFeatureSequence(
        features=features,
        frame_mask=np.ones(4, dtype=bool),
        keypoint_mask=np.ones((4, len(keypoints)), dtype=bool),
        frame_ids=("0", "1", "2", "3"),
    )
    graph = SkeletonGraphBuilder(skeleton_connections=connections).build(sequence)

    assert graph.edge_index.shape == (2, 24)
    assert graph.edge_features.shape == (4, 24, 9)

    expected_edges = []
    for source, target in connections:
        delta = float(target - source)
        distance = float(np.sqrt(delta**2 + (2.0 * delta) ** 2))
        source_confidence = source / 12.0
        target_confidence = target / 12.0
        forward = [
            delta, 2.0 * delta, distance,
            3.0 * delta, 4.0 * delta, 5.0 * delta, 6.0 * delta,
            source_confidence, target_confidence,
        ]
        reverse = [
            -delta, -2.0 * delta, distance,
            -3.0 * delta, -4.0 * delta, -5.0 * delta, -6.0 * delta,
            target_confidence, source_confidence,
        ]
        expected_edges.extend((forward, reverse))

    expected = np.asarray(expected_edges, dtype=np.float32)
    np.testing.assert_allclose(
        graph.edge_features,
        np.broadcast_to(expected, (4, 24, 9)),
    )


# =========================================================
# Canonical CBAS topology regression
# =========================================================

def test_canonical_cbas_topology_builds_all_directed_edge_features():
    from chicken_behavior_lab.core.enums.keypoints import KeypointType
    from chicken_behavior_lab.skeleton.base import CBAS_SKELETON_CONNECTIONS

    keypoints = tuple(KeypointType)
    keypoint_to_index = {
        keypoint: index
        for index, keypoint in enumerate(keypoints)
    }
    connections = [
        (keypoint_to_index[source], keypoint_to_index[target])
        for source, target in CBAS_SKELETON_CONNECTIONS
    ]

    assert len(keypoints) == 13
    assert len(connections) == 12

    features = np.zeros(
        (4, len(keypoints), 7),
        dtype=np.float32,
    )
    node_indices = np.arange(len(keypoints), dtype=np.float32)
    features[:, :, 0] = node_indices
    features[:, :, 1] = 2.0 * node_indices

    sequence = TemporalFeatureSequence(
        features=features,
        frame_mask=np.ones(4, dtype=bool),
        keypoint_mask=np.ones((4, len(keypoints)), dtype=bool),
        frame_ids=("0", "1", "2", "3"),
    )

    graph = SkeletonGraphBuilder(
        skeleton_connections=connections,
    ).build(sequence)

    assert graph.edge_index.shape == (2, 24)
    assert graph.edge_features.shape == (4, 24, 3)

    expected_edge_features = []
    for source, target in connections:
        delta = float(target - source)
        distance = float(np.sqrt(delta**2 + (2.0 * delta) ** 2))
        expected_edge_features.extend(
            [
                [delta, 2.0 * delta, distance],
                [-delta, -2.0 * delta, distance],
            ]
        )

    expected = np.asarray(expected_edge_features, dtype=np.float32)
    np.testing.assert_allclose(
        graph.edge_features,
        np.broadcast_to(expected, (4, 24, 3)),
    )
