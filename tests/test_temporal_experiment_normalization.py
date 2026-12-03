from __future__ import annotations

import numpy as np
import pytest

from chicken_behavior_lab.core.enums.keypoints import KeypointType
from chicken_behavior_lab.dataset.sample import GraphSample
from chicken_behavior_lab.experiments.temporal_experiment import (
    TemporalExperimentConfig,
    _apply_motion_normalization,
)
from chicken_behavior_lab.graphs.temporal_skeleton_graph import TemporalSkeletonGraph


KEYPOINTS = tuple(KeypointType)
EDGE_INDEX = np.asarray(
    [[0, 1, 1, 0], [1, 0, 2, 2]],
    dtype=np.int64,
)


def make_sample(
    sample_id: str,
    velocity: float,
    keypoint_order: tuple[KeypointType, ...] = KEYPOINTS,
) -> GraphSample:
    features = np.zeros((2, len(keypoint_order), 7), dtype=np.float32)
    center = keypoint_order.index(KeypointType.BODY_CENTER)
    left = keypoint_order.index(KeypointType.LEFT_HIP)
    right = keypoint_order.index(KeypointType.RIGHT_HIP)

    for frame in range(2):
        features[frame, :, 0] = np.arange(len(keypoint_order), dtype=np.float32)
        features[frame, :, 1] = 1.0
        features[frame, center, :2] = (5.0, 5.0)
        features[frame, left, :2] = (0.0, 5.0)
        features[frame, right, :2] = (10.0, 5.0)
        features[frame, :, 2:4] = (velocity, velocity + 1.0)
        features[frame, :, 4:6] = (velocity + 2.0, velocity + 3.0)
        features[frame, :, 6] = 0.9

    graph = TemporalSkeletonGraph(
        node_features=features,
        edge_index=EDGE_INDEX.copy(),
        frame_mask=np.ones(2, dtype=bool),
        node_mask=np.ones((2, len(keypoint_order)), dtype=bool),
        edge_features=np.zeros((2, EDGE_INDEX.shape[1], 9), dtype=np.float32),
        frame_ids=("0", "1"),
        keypoint_types=keypoint_order,
    )
    return GraphSample(
        graph=graph,
        label=0,
        behavior_id="feeding",
        sample_id=sample_id,
        metadata={
            "video_id": sample_id,
            "track_id": "track_1",
            "start_frame": 0,
            "end_frame": 1,
        },
    )


def test_motion_normalization_fits_training_samples_only_and_reuses_stats():
    train = [make_sample("train_video", 1.0)]
    validation = [make_sample("validation_video", 101.0)]
    test = [make_sample("test_video", 201.0)]

    normalizer, metadata = _apply_motion_normalization(train, validation, test)

    np.testing.assert_allclose(normalizer.statistics.velocity_mean, [1.0, 2.0])
    np.testing.assert_allclose(normalizer.statistics.acceleration_mean, [3.0, 4.0])
    assert metadata["fit_scope"] == "train_only"
    assert metadata["enabled"] is True

    # Validation and test values are transformed using the training statistics,
    # not used to refit the normalizer.
    assert validation[0].graph.node_features[0, 0, 2] > 1e6
    assert test[0].graph.node_features[0, 0, 2] > validation[0].graph.node_features[0, 0, 2]


def test_normalization_rebuilds_edge_features_from_transformed_nodes():
    samples = [make_sample("train_video", 1.0)]
    _, metadata = _apply_motion_normalization(samples, [], [])

    graph = samples[0].graph
    source, target = EDGE_INDEX
    expected_dx = (
        graph.node_features[:, target, 0] - graph.node_features[:, source, 0]
    )
    np.testing.assert_allclose(graph.edge_features[:, :, 0], expected_dx)
    assert metadata["statistics"]["velocity_mean"] == [1.0, 2.0]
    assert graph.edge_features.shape == (2, EDGE_INDEX.shape[1], 9)


def test_normalization_uses_declared_keypoint_order_not_enum_order():
    keypoint_order = tuple(reversed(KEYPOINTS))
    sample = make_sample("reordered_video", 1.0, keypoint_order)
    _, metadata = _apply_motion_normalization([sample], [], [])

    assert metadata["keypoint_order"] == [item.value for item in keypoint_order]
    assert sample.graph.keypoint_types == keypoint_order


def test_normalization_rejects_conflicting_graph_and_metadata_keypoint_orders():
    sample = make_sample("conflicting_order_video", 1.0)
    sample.metadata["keypoint_order"] = [
        item.value for item in reversed(KEYPOINTS)
    ]
    with pytest.raises(ValueError, match="declare different node orders"):
        _apply_motion_normalization([sample], [], [])


def test_normalization_rejects_missing_keypoint_order():
    sample = make_sample("missing_order_video", 1.0)
    sample.graph.keypoint_types = None
    with pytest.raises(ValueError, match="explicit graph.keypoint_types"):
        _apply_motion_normalization([sample], [], [])


def test_invalid_validation_schema_does_not_partially_mutate_training_graphs():
    train = make_sample("train_video", 1.0)
    validation = make_sample("validation_video", 101.0)
    validation.graph.keypoint_types = None
    original_train_features = train.graph.node_features.copy()

    with pytest.raises(ValueError, match="explicit graph.keypoint_types"):
        _apply_motion_normalization([train], [validation], [])

    np.testing.assert_array_equal(train.graph.node_features, original_train_features)


def test_normalization_rejects_shared_graph_objects_across_splits():
    shared = make_sample("shared_video", 1.0)
    validation_wrapper = GraphSample(
        graph=shared.graph,
        label=shared.label,
        behavior_id=shared.behavior_id,
        sample_id="validation_wrapper",
        metadata={
            "video_id": "validation_video",
            "track_id": "track_1",
            "start_frame": 0,
            "end_frame": 1,
        },
    )
    with pytest.raises(ValueError, match="cannot be shared"):
        _apply_motion_normalization([shared], [validation_wrapper], [])


def test_normalization_rejects_non_binary_temporal_masks():
    sample = make_sample("invalid_mask_video", 1.0)
    sample.graph.node_mask = sample.graph.node_mask.astype(np.int8)
    sample.graph.node_mask[0, 0] = 2
    with pytest.raises(ValueError, match="node_mask must contain only boolean or 0/1"):
        _apply_motion_normalization([sample], [], [])


def test_normalization_requires_canonical_seven_channel_features():
    sample = make_sample("train_video", 1.0)
    sample.graph.node_features = sample.graph.node_features[:, :, :4]
    with pytest.raises(ValueError, match="canonical seven-channel"):
        _apply_motion_normalization([sample], [], [])


def test_normalization_config_is_opt_in_and_validated():
    assert TemporalExperimentConfig().normalize_motion_features is False
    with pytest.raises(ValueError, match="must be a boolean"):
        TemporalExperimentConfig(normalize_motion_features="yes").validate()
