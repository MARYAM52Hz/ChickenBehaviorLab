from __future__ import annotations

import numpy as np
import pytest
import torch

from chicken_behavior_lab.dataset.sample import GraphSample
from chicken_behavior_lab.dataset.temporal_pyg_dataset import TemporalPyGDataset
from chicken_behavior_lab.dataset.temporal_collate import TemporalCollator
from chicken_behavior_lab.graph.graph import TemporalSkeletonGraph


def make_sample(sample_id: str, length: int, start: int):
    features = np.ones((length, 3, 2), dtype=np.float32)
    frame_mask = np.ones(length, dtype=bool)
    node_mask = np.ones((length, 3), dtype=bool)
    if length > 1:
        node_mask[1, 2] = False
    graph = TemporalSkeletonGraph(
        node_features=features,
        edge_index=np.asarray([[0, 1, 1, 2], [1, 0, 2, 1]], dtype=np.int64),
        frame_mask=frame_mask,
        node_mask=node_mask,
        edge_features=np.ones((length, 4, 2), dtype=np.float32),
    )
    return GraphSample(
        graph=graph,
        label=0,
        behavior_id="feeding",
        sample_id=sample_id,
        metadata={
            "video_id": f"video_{sample_id}",
            "track_id": 1,
            "start_frame": start,
            "end_frame": start + length - 1,
        },
    )


def test_temporal_collator_pads_variable_length_samples_and_preserves_masks():
    dataset = TemporalPyGDataset([
        make_sample("short", 2, 10),
        make_sample("long", 4, 20),
    ])
    batch = TemporalCollator()([dataset[0], dataset[1]])

    assert batch.x.shape == (2, 4, 3, 2)
    assert batch.frame_mask.tolist() == [
        [True, True, False, False],
        [True, True, True, True],
    ]
    assert batch.node_mask.shape == (2, 4, 3)
    assert batch.edge_mask.shape == (2, 4, 4)
    assert not batch.node_mask[0, 2:].any()
    assert not batch.edge_mask[0, 2:].any()
    assert batch.edge_attr.shape == (2, 4, 4, 2)
    assert len(batch.frame_batches) == 4
    assert batch.frame_batches[0].num_graphs == 2
    assert batch.frame_batches[0].edge_attr.shape[0] == 8
    # At t=1, the two edges incident to the invalid third node are omitted
    # from that sample's message-passing graph.
    assert batch.frame_batches[1].edge_attr.shape[0] == 4


def test_temporal_collator_preserves_declared_feature_schema():
    samples = [make_sample("schema_a", 2, 0), make_sample("schema_b", 3, 10)]
    for sample in samples:
        sample.metadata["keypoint_order"] = ("beak", "head", "neck")
        sample.metadata["node_feature_names"] = ("x", "y")

    dataset = TemporalPyGDataset(samples)
    batch = TemporalCollator()([dataset[0], dataset[1]])

    assert batch.keypoint_order == ("beak", "head", "neck")
    assert batch.node_feature_names == ("x", "y")


def test_temporal_collator_rejects_inconsistent_keypoint_order():
    first = make_sample("schema_a", 2, 0)
    second = make_sample("schema_b", 2, 10)
    first.metadata["keypoint_order"] = ("beak", "head", "neck")
    second.metadata["keypoint_order"] = ("head", "beak", "neck")

    first_item = TemporalPyGDataset([first])[0]
    second_item = TemporalPyGDataset([second])[0]
    with pytest.raises(ValueError, match="same keypoint_order"):
        TemporalCollator()([first_item, second_item])


def test_temporal_batch_to_device():
    dataset = TemporalPyGDataset([make_sample("single", 2, 0)])
    batch = TemporalCollator()([dataset[0]]).to(torch.device("cpu"))
    assert batch.x.device.type == "cpu"
    assert batch.frame_mask.device.type == "cpu"
    assert batch.node_mask.device.type == "cpu"
    assert batch.edge_mask.device.type == "cpu"
    assert batch.frame_batches[0].x.device.type == "cpu"



def test_temporal_batch_rejects_edge_mask_inconsistent_with_node_masks():
    dataset = TemporalPyGDataset([make_sample("mask_mismatch", 2, 0)])
    batch = TemporalCollator()([dataset[0]])
    batch.edge_mask[0, 0, 0] = False

    import pytest
    with pytest.raises(ValueError, match="edge_mask must match"):
        batch.validate()


def test_temporal_batch_rejects_non_finite_edge_attributes():
    dataset = TemporalPyGDataset([make_sample("non_finite_edge", 2, 0)])
    batch = TemporalCollator()([dataset[0]])
    batch.edge_attr[0, 0, 0, 0] = float("nan")

    import pytest
    with pytest.raises(ValueError, match="edge_attr must contain only finite"):
        batch.validate()


def test_temporal_batch_rejects_non_boolean_masks():
    dataset = TemporalPyGDataset([make_sample("mask_dtype", 2, 0)])
    batch = TemporalCollator()([dataset[0]])
    batch.frame_mask = batch.frame_mask.to(torch.float32)

    import pytest
    with pytest.raises(TypeError, match="frame_mask must use torch.bool"):
        batch.validate()
