from __future__ import annotations

import numpy as np
import pytest

from chicken_behavior_lab.core.enums.keypoints import KeypointType
from chicken_behavior_lab.dataset.sample import GraphSample
from chicken_behavior_lab.annotations.schema import AnnotationSet, BehaviorAnnotation
from chicken_behavior_lab.experiments.temporal_experiment import (
    TemporalExperiment,
    TemporalExperimentConfig,
    _apply_motion_normalization,
)
from chicken_behavior_lab.features.edge_contract import build_combined_edge_features
from chicken_behavior_lab.graph.graph import TemporalSkeletonGraph as LegacyTemporalSkeletonGraph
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


def test_normalization_uses_graph_native_feature_names_without_metadata():
    sample = make_sample("graph_schema_video", 1.0)
    sample.graph.feature_names = (
        "x", "y", "vx", "vy", "ax", "ay", "confidence",
    )

    _apply_motion_normalization([sample], [], [])

    assert sample.graph.feature_names == (
        "x", "y", "vx", "vy", "ax", "ay", "confidence",
    )
    assert tuple(sample.metadata["node_feature_names"]) == sample.graph.feature_names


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

def test_experiment_prepare_data_applies_train_only_normalization():
    group_specs = [
        ("video_001", "feeding", 1.0),
        ("video_002", "feeding", 2.0),
        ("video_003", "feeding", 3.0),
        ("video_004", "walking", 4.0),
        ("video_005", "walking", 5.0),
        ("video_006", "walking", 6.0),
        ("video_007", "resting", 7.0),
        ("video_008", "resting", 8.0),
        ("video_009", "resting", 9.0),
    ]
    edge_index = np.asarray(
        [[0, 1, 1, 2], [1, 0, 2, 1]], dtype=np.int64
    )
    keypoint_order = tuple(KeypointType)
    keypoint_indices = {
        keypoint: keypoint_order.index(keypoint)
        for keypoint in (
            KeypointType.BODY_CENTER,
            KeypointType.LEFT_HIP,
            KeypointType.RIGHT_HIP,
        )
    }

    graph_samples = []
    annotation_sets = []
    motion_by_video = {}
    for video_id, behavior, motion_value in group_specs:
        motion_by_video[video_id] = motion_value
        features = np.zeros((4, len(keypoint_order), 7), dtype=np.float32)
        for frame_index in range(4):
            features[frame_index, :, 0] = np.arange(len(keypoint_order))
            features[frame_index, :, 1] = 1.0
            features[frame_index, :, 2:4] = (
                motion_value, motion_value + 0.5
            )
            features[frame_index, :, 4:6] = (
                motion_value + 1.0, motion_value + 1.5
            )
            features[frame_index, :, 6] = 0.9
            features[frame_index, keypoint_indices[KeypointType.BODY_CENTER], :2] = (5.0, 5.0)
            features[frame_index, keypoint_indices[KeypointType.LEFT_HIP], :2] = (0.0, 5.0)
            features[frame_index, keypoint_indices[KeypointType.RIGHT_HIP], :2] = (10.0, 5.0)

        edge_features = build_combined_edge_features(features, edge_index)
        graph_samples.append(
            GraphSample(
                graph=LegacyTemporalSkeletonGraph(
                    node_features=features,
                    edge_index=edge_index.copy(),
                    frame_mask=np.ones(4, dtype=bool),
                    node_mask=np.ones((4, len(keypoint_order)), dtype=bool),
                    edge_features=edge_features,
                ),
                label=0,
                behavior_id=behavior,
                sample_id=f"{video_id}_track_1_annotation",
                metadata={
                    "video_id": video_id,
                    "track_id": "track_1",
                    "start_frame": 0,
                    "end_frame": 3,
                    "keypoint_order": tuple(item.value for item in keypoint_order),
                    "node_feature_names": (
                        "x", "y", "vx", "vy", "ax", "ay", "confidence"
                    ),
                },
            )
        )
        annotation_sets.append(
            AnnotationSet(
                video_id=video_id,
                annotations=(
                    BehaviorAnnotation(
                        annotation_id=f"annotation_{video_id}",
                        track_id=1,
                        start_frame=0,
                        end_frame=3,
                        behavior_id=behavior,
                    ),
                ),
            )
        )

    experiment = TemporalExperiment(
        model_config=None,
        config=TemporalExperimentConfig(
            train_ratio=0.67,
            validation_ratio=0.22,
            test_ratio=0.11,
            group_key="video_id",
            split_seed=42,
            normalize_motion_features=True,
        ),
    )
    data = experiment.prepare_data(graph_samples, annotation_sets)

    assert data.normalization_metadata["enabled"] is True
    assert data.normalization_metadata["fit_scope"] == "train_only"
    expected_velocity_mean = np.mean(
        [motion_by_video[video_id] for video_id in data.split_result.train_groups]
    )
    np.testing.assert_allclose(
        data.normalization_metadata["statistics"]["velocity_mean"][0],
        expected_velocity_mean,
    )
    for sample in data.train_samples + data.validation_samples + data.test_samples:
        expected_edges = build_combined_edge_features(
            sample.graph.node_features,
            sample.graph.edge_index,
            tuple(sample.metadata["node_feature_names"]),
        )
        edge_valid = (
            sample.graph.frame_mask[:, None]
            & sample.graph.node_mask[:, sample.graph.edge_index[0]]
            & sample.graph.node_mask[:, sample.graph.edge_index[1]]
        )
        expected_edges[~edge_valid] = 0.0
        np.testing.assert_allclose(sample.graph.edge_features, expected_edges)

def test_invalid_staged_graph_does_not_partially_mutate_training_samples():
    train = make_sample("train_video", 1.0)
    invalid_validation = make_sample("invalid_validation_video", 101.0)
    invalid_validation.graph.frame_ids = ("only_one_frame",)
    original_features = train.graph.node_features.copy()
    original_edges = train.graph.edge_features.copy()
    original_metadata = dict(train.metadata)

    with pytest.raises(ValueError, match="frame_ids length"):
        _apply_motion_normalization([train], [invalid_validation], [])

    np.testing.assert_array_equal(train.graph.node_features, original_features)
    np.testing.assert_array_equal(train.graph.edge_features, original_edges)
    assert train.metadata == original_metadata

