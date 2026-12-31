from __future__ import annotations

import numpy as np
import pytest

from chicken_behavior_lab.graphs.spatiotemporal_graph import SpatioTemporalGraph


def make_graph(**overrides) -> SpatioTemporalGraph:
    values = {
        "node_features": np.ones((4, 2), dtype=np.float32),
        "edge_index": np.asarray([[0, 1], [1, 2]], dtype=np.int64),
        "edge_features": np.ones((2, 3), dtype=np.float32),
        "edge_type": np.asarray([0, 1], dtype=np.int64),
        "frame_ids": ("0", "1"),
        "num_frames": 2,
        "num_keypoints": 2,
        "frame_mask": np.asarray([True, True]),
        "node_mask": np.asarray([True, True, True, True]),
    }
    values.update(overrides)
    return SpatioTemporalGraph(**values)


@pytest.mark.parametrize(
    "values",
    [
        np.asarray([[1 + 2j, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]]),
        np.asarray([[np.nan, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]]),
        np.asarray([["1", "0"], ["0", "1"], ["1", "0"], ["0", "1"]]),
        np.asarray([[True, False], [False, True], [True, False], [False, True]]),
    ],
)
def test_validate_rejects_non_real_or_non_finite_node_features(values):
    with pytest.raises((TypeError, ValueError), match="node_features"):
        make_graph(node_features=values).validate()


@pytest.mark.parametrize(
    "values",
    [
        np.asarray([[1 + 2j, 0.0], [0.0, 1.0]]),
        np.asarray([[np.inf, 0.0], [0.0, 1.0]]),
        np.asarray([["1", "0"], ["0", "1"]]),
        np.asarray([[True, False], [False, True]]),
    ],
)
def test_validate_rejects_non_real_or_non_finite_edge_features(values):
    with pytest.raises((TypeError, ValueError), match="edge_features"):
        make_graph(edge_features=values).validate()


@pytest.mark.parametrize(
    "edge_index",
    [
        np.asarray([[0.0, 1.0], [1.0, 2.0]]),
        np.asarray([[False, True], [True, False]], dtype=bool),
        np.asarray([["0", "1"], ["1", "2"]]),
        np.asarray([[0 + 1j, 1 + 0j], [1 + 0j, 2 + 0j]]),
    ],
)
def test_validate_rejects_non_integer_edge_indices(edge_index):
    with pytest.raises(TypeError, match="edge_index.*integer"):
        make_graph(edge_index=edge_index).validate()


@pytest.mark.parametrize(
    "edge_type",
    [
        np.asarray([0.0, 1.0]),
        np.asarray([False, True], dtype=bool),
        np.asarray(["0", "1"]),
        np.asarray([0 + 0j, 1 + 0j]),
    ],
)
def test_validate_rejects_non_integer_edge_types(edge_type):
    with pytest.raises(TypeError, match="edge_type.*integer"):
        make_graph(edge_type=edge_type).validate()


def test_validate_rejects_edge_types_outside_spatial_temporal_contract():
    with pytest.raises(ValueError, match="edge_type must contain only"):
        make_graph(edge_type=np.asarray([0, 2], dtype=np.int64)).validate()


@pytest.mark.parametrize(
    ("field", "mask"),
    [
        ("frame_mask", np.asarray([True, 0.5])),
        ("frame_mask", np.asarray([True, np.nan])),
        ("frame_mask", np.asarray([1 + 0j, 0 + 0j])),
        ("frame_mask", np.asarray(["1", "0"])),
        ("node_mask", np.asarray([True, False, 2, True])),
        ("node_mask", np.asarray([True, False, np.inf, True])),
        ("node_mask", np.asarray([1 + 0j, 0 + 0j, 1 + 0j, 0 + 0j])),
        ("node_mask", np.asarray(["1", "0", "1", "0"])),
    ],
)
def test_validate_rejects_non_binary_or_non_real_masks(field, mask):
    with pytest.raises((TypeError, ValueError), match=field):
        make_graph(**{field: mask}).validate()


def test_validate_accepts_integer_indices_and_binary_numeric_masks():
    graph = make_graph(
        edge_index=np.asarray([[0, 1], [1, 2]], dtype=np.int32),
        edge_type=np.asarray([0, 1], dtype=np.int32),
        frame_mask=np.asarray([1, 1], dtype=np.uint8),
        node_mask=np.asarray([1, 1, 0, 1], dtype=np.uint8),
    )
    graph.validate()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("num_frames", 2.0),
        ("num_frames", True),
        ("num_keypoints", 0),
        ("num_keypoints", -1),
    ],
)
def test_validate_rejects_invalid_frame_and_keypoint_counts(field, value):
    with pytest.raises((TypeError, ValueError), match=field):
        make_graph(**{field: value}).validate()
