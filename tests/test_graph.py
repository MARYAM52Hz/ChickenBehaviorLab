"""Tests for temporal graph construction and the shared edge contract."""

import numpy as np

from chicken_behavior_lab.features.temporal_features import TemporalFeatureSequence
from chicken_behavior_lab.core.enums.keypoints import KeypointType
from chicken_behavior_lab.graph.graph import SkeletonGraph, TemporalSkeletonGraph
from chicken_behavior_lab.graphs.temporal_skeleton_graph import (
    TemporalSkeletonGraph as NewTemporalSkeletonGraph,
)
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


def test_legacy_skeleton_graph_validates_and_retains_node_schema():
    graph = SkeletonGraph(
        node_features=np.zeros((3, 2), dtype=np.float32),
        edge_index=np.empty((2, 0), dtype=np.int64),
        keypoint_types=("beak", "head", "neck"),
        feature_names=("x", "y"),
    )
    graph.validate()
    assert graph.keypoint_types == ("beak", "head", "neck")
    assert graph.feature_names == ("x", "y")


def test_legacy_skeleton_graph_rejects_noncanonical_keypoint_schema():
    import pytest
    graph = SkeletonGraph(
        node_features=np.zeros((3, 2), dtype=np.float32),
        edge_index=np.empty((2, 0), dtype=np.int64),
        keypoint_types=("beak", "head", "unknown"),
    )
    with pytest.raises(ValueError, match="unknown canonical keypoint"):
        graph.validate()


def test_temporal_graph_shape():
    graph = SkeletonGraphBuilder([(0, 1), (1, 2)]).build(create_sequence())
    assert graph.node_features.shape == (4, 3, 7)
    assert graph.edge_index.shape == (2, 4)


def test_core_graph_builder_preserves_keypoint_and_feature_order():
    sequence = create_sequence()
    sequence.keypoint_types = (
        KeypointType.BEAK,
        KeypointType.HEAD,
        KeypointType.NECK,
    )
    sequence.feature_names = (
        "x", "y", "vx", "vy", "ax", "ay", "confidence",
    )

    graph = SkeletonGraphBuilder([(0, 1), (1, 2)]).build(sequence)

    assert graph.keypoint_types == sequence.keypoint_types
    assert graph.feature_names == sequence.feature_names


def test_core_graph_rejects_misaligned_feature_names():
    import pytest
    graph = TemporalSkeletonGraph(
        node_features=np.zeros((2, 3, 7), dtype=np.float32),
        edge_index=np.empty((2, 0), dtype=np.int64),
        feature_names=("x", "y"),
    )
    with pytest.raises(ValueError, match="feature_names length"):
        graph.validate()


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



def _new_temporal_graph(**overrides):
    values = {
        "node_features": np.zeros((2, 3, 4), dtype=np.float32),
        "edge_index": np.asarray([[0, 1], [1, 0]], dtype=np.int64),
        "edge_features": np.zeros((2, 2, 3), dtype=np.float32),
        "frame_ids": ("0", "1"),
    }
    values.update(overrides)
    return NewTemporalSkeletonGraph(**values)


def test_new_temporal_graph_rejects_non_finite_node_features():
    import pytest

    nodes = np.zeros((2, 3, 4), dtype=np.float32)
    nodes[0, 1, 2] = np.nan
    with pytest.raises(ValueError, match="node_features must contain only finite"):
        _new_temporal_graph(node_features=nodes).validate()


def test_new_temporal_graph_rejects_non_finite_edge_features():
    import pytest

    edges = np.zeros((2, 2, 3), dtype=np.float32)
    edges[1, 0, 1] = np.inf
    with pytest.raises(ValueError, match="edge_features must contain only finite"):
        _new_temporal_graph(edge_features=edges).validate()


def test_new_temporal_graph_rejects_non_integer_edge_index():
    import pytest

    with pytest.raises(TypeError, match="edge_index must use an integer dtype"):
        _new_temporal_graph(
            edge_index=np.asarray([[0.0, 1.5], [1.0, 0.0]], dtype=np.float64)
        ).validate()


def test_new_temporal_graph_rejects_non_binary_masks():
    import pytest

    with pytest.raises(ValueError, match="frame_mask must contain only boolean or 0/1"):
        _new_temporal_graph(
            frame_mask=np.asarray([1, 2], dtype=np.int64)
        ).validate()


def test_new_temporal_graph_rejects_complex_masks():
    import pytest

    with pytest.raises(TypeError, match="node_mask must use boolean or real numeric"):
        _new_temporal_graph(
            node_mask=np.ones((2, 3), dtype=np.complex64)
        ).validate()


def test_new_temporal_graph_rejects_empty_feature_dimensions():
    import pytest

    with pytest.raises(ValueError, match="non-zero T, V, and F"):
        _new_temporal_graph(
            node_features=np.zeros((2, 3, 0), dtype=np.float32)
        ).validate()
