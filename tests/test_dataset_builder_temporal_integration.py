from __future__ import annotations

import numpy as np

from chicken_behavior_lab.annotations.labels import BehaviorLabel, BehaviorLabelEncoder
from chicken_behavior_lab.annotations.schema import AnnotationSet, BehaviorAnnotation
from chicken_behavior_lab.dataset.builder import DatasetBuilder
from chicken_behavior_lab.dataset.temporal_pyg_dataset import TemporalPyGDataset
from chicken_behavior_lab.features.temporal_features import TemporalFeatureSequence
from chicken_behavior_lab.graphs.temporal_graph_builder import TemporalSkeletonGraphBuilder


def test_dataset_builder_output_flows_into_temporal_pyg_dataset() -> None:
    sequence = TemporalFeatureSequence(
        features=np.asarray(
            [
                [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]],
                [[0.5, 0.0], [1.5, 1.0], [2.5, 2.0]],
            ],
            dtype=np.float32,
        ),
        frame_mask=np.asarray([True, True], dtype=bool),
        keypoint_mask=np.ones((2, 3), dtype=bool),
        frame_ids=("100", "101"),
        feature_names=("position_x", "position_y"),
    )
    label_encoder = BehaviorLabelEncoder(
        [BehaviorLabel(behavior_id="walking", name="Walking")]
    )
    graph_builder = TemporalSkeletonGraphBuilder(
        np.asarray([[0, 1], [1, 2]], dtype=np.int64)
    )
    dataset_builder = DatasetBuilder(
        graph_builder=graph_builder,
        label_encoder=label_encoder,
        feature_sequence_provider=lambda *_: sequence,
    )
    annotations = AnnotationSet(
        video_id="video_001",
        annotations=(
            BehaviorAnnotation(
                annotation_id="ann_001",
                track_id=7,
                behavior_id="walking",
                start_frame=100,
                end_frame=101,
            ),
        ),
    )

    graph_dataset = dataset_builder.build(annotations)
    temporal_dataset = TemporalPyGDataset(graph_dataset.samples)
    item = temporal_dataset[0]

    assert len(graph_dataset) == 1
    assert len(temporal_dataset) == 1
    assert item.x.shape == (2, 3, 2)
    assert item.edge_index.shape == (2, 4)
    assert item.edge_attr.shape == (2, 4, 9)
    assert item.frame_mask.tolist() == [True, True]
    assert item.node_mask.shape == (2, 3)
    assert item.y.tolist() == [0]
    assert item.video_id == "video_001"
    assert item.track_id == "track_7"
    assert item.start_frame == 100
    assert item.end_frame == 101
