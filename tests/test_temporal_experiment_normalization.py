from __future__ import annotations

import numpy as np
import pytest

from chicken_behavior_lab.core.enums.keypoints import KeypointType
from chicken_behavior_lab.dataset.sample import GraphSample
from chicken_behavior_lab.experiments.temporal_experiment import (
    TemporalExperimentConfig,
    _apply_motion_normalization,
)
from chicken_behavior_lab.graph.graph import TemporalSkeletonGraph


KEYPOINTS = tuple(KeypointType)
EDGE_INDEX = np.asarray(
    [[0, 1, 1, 0], [1, 0, 2, 2]],
    dtype=np.int64,
)


def make_sample(sample_id: str, velocity: float) -> GraphSample:
    features = np.zeros((2, len(KEYPOINTS), 7), dtype=np.float32)
    center = KEYPOINTS.index(KeypointType.BODY_CENTER)
    left = KEYPOINTS.index(KeypointType.LEFT_HIP)
    right = KEYPOINTS.index(KeypointType.RIGHT_HIP)

    for frame in range(2):
        features[frame, :, 0] = np.arange(len(KEYPOINTS), dtype=np.float32)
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
        node_mask=np.ones((2, len(KEYPOINTS)), dtype=bool),
        edge_features=np.zeros((2, EDGE_INDEX.shape[1], 9), dtype=np.float32),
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


def test_normalization_requires_canonical_seven_channel_features():
    sample = make_sample("train_video", 1.0)
    sample.graph.node_features = sample.graph.node_features[:, :, :4]
    with pytest.raises(ValueError, match="canonical seven-channel"):
        _apply_motion_normalization([sample], [], [])


def test_normalization_config_is_opt_in_and_validated():
    assert TemporalExperimentConfig().normalize_motion_features is False
    with pytest.raises(ValueError, match="must be a boolean"):
        TemporalExperimentConfig(normalize_motion_features="yes").validate()
