from __future__ import annotations

import numpy as np
import torch

from chicken_behavior_lab.dataset.sample import GraphSample
from chicken_behavior_lab.dataset.temporal_collate import make_temporal_dataloader
from chicken_behavior_lab.dataset.temporal_pyg_dataset import TemporalPyGDataset
from chicken_behavior_lab.graph.graph import TemporalSkeletonGraph
from chicken_behavior_lab.models.temporal_behavior_gnn import TemporalBehaviorGNN


def make_sample(sample_id: str, length: int, offset: int) -> GraphSample:
    rng = np.random.default_rng(offset)
    features = rng.normal(size=(length, 5, 8)).astype(np.float32)
    frame_mask = np.ones(length, dtype=bool)
    node_mask = np.ones((length, 5), dtype=bool)
    node_mask[0, 4] = False
    if length > 2:
        frame_mask[1] = False
        node_mask[1] = False
    graph = TemporalSkeletonGraph(
        node_features=features,
        edge_index=np.asarray([[0, 1, 1, 2, 2, 3, 3, 4], [1, 0, 2, 1, 3, 2, 4, 3]], dtype=np.int64),
        frame_mask=frame_mask,
        node_mask=node_mask,
        edge_features=rng.normal(size=(length, 8, 4)).astype(np.float32),
    )
    return GraphSample(
        graph=graph,
        label=offset % 2,
        behavior_id=("feeding", "walking")[offset % 2],
        sample_id=sample_id,
        metadata={
            "video_id": f"video_{sample_id}",
            "track_id": "track_1",
            "start_frame": 0,
            "end_frame": length - 1,
        },
    )


def make_model() -> TemporalBehaviorGNN:
    return TemporalBehaviorGNN(
        node_feature_dim=8,
        edge_feature_dim=4,
        spatial_hidden_dim=16,
        temporal_hidden_dim=24,
        num_classes=2,
        num_gnn_layers=1,
        num_gru_layers=1,
        dropout=0.0,
    )


def make_batch():
    dataset = TemporalPyGDataset([
        make_sample("short", 3, 0),
        make_sample("long", 5, 1),
    ])
    loader = make_temporal_dataloader(dataset, batch_size=2, shuffle=False)
    return next(iter(loader))


def test_temporal_behavior_gnn_forward_with_padding_and_internal_gaps():
    batch = make_batch()
    assert batch.x.shape == (2, 5, 5, 8)
    assert batch.frame_mask[0].tolist() == [True, False, True, False, False]
    logits = make_model()(batch)
    assert logits.shape == (2, 2)
    assert torch.isfinite(logits).all()


def test_temporal_behavior_gnn_backward():
    batch = make_batch()
    model = make_model()
    loss = model(batch).square().mean()
    loss.backward()
    gradients = [p.grad for p in model.parameters() if p.requires_grad]
    assert any(g is not None and torch.isfinite(g).all() for g in gradients)



def test_temporal_gnn_handles_empty_spatial_edge_set_end_to_end():
    length = 3
    graph = TemporalSkeletonGraph(
        node_features=np.ones((length, 5, 8), dtype=np.float32),
        edge_index=np.empty((2, 0), dtype=np.int64),
        frame_mask=np.ones(length, dtype=bool),
        node_mask=np.ones((length, 5), dtype=bool),
        edge_features=np.empty((length, 0, 9), dtype=np.float32),
    )
    sample = GraphSample(
        graph=graph,
        label=0,
        behavior_id="feeding",
        sample_id="empty_edges",
        metadata={
            "video_id": "video_empty",
            "track_id": "track_1",
            "start_frame": 10,
            "end_frame": 12,
        },
    )
    dataset = TemporalPyGDataset([sample])
    loader = make_temporal_dataloader(dataset, batch_size=1, shuffle=False)
    batch = next(iter(loader))
    model = TemporalBehaviorGNN(
        node_feature_dim=8,
        edge_feature_dim=9,
        spatial_hidden_dim=16,
        temporal_hidden_dim=24,
        num_classes=2,
        num_gnn_layers=1,
        num_gru_layers=1,
        dropout=0.0,
    )

    assert batch.edge_index.shape == (2, 0)
    assert batch.edge_attr.shape == (1, length, 0, 9)
    assert batch.frame_batches[0].edge_index.shape == (2, 0)
    assert batch.frame_batches[0].edge_attr.shape == (0, 9)
    logits = model(batch)
    assert logits.shape == (1, 2)
    assert torch.isfinite(logits).all()


def test_temporal_dataset_rejects_inconsistent_declared_node_feature_order():
    import pytest

    names = ("x", "y", "vx", "vy", "ax", "ay", "confidence", "extra")
    first = make_sample("schema_a", 3, 0)
    second = make_sample("schema_b", 3, 1)
    first.metadata["node_feature_names"] = names
    second.metadata["node_feature_names"] = (
        "y", "x", "vx", "vy", "ax", "ay", "confidence", "extra"
    )

    with pytest.raises(ValueError, match="same node feature names and order"):
        TemporalPyGDataset([first, second])


def test_temporal_dataset_rejects_mixed_declared_and_undeclared_node_schema():
    import pytest

    first = make_sample("schema_declared", 3, 0)
    second = make_sample("schema_legacy", 3, 1)
    first.metadata["node_feature_names"] = (
        "x", "y", "vx", "vy", "ax", "ay", "confidence", "extra"
    )

    with pytest.raises(ValueError, match="either declare node_feature_names"):
        TemporalPyGDataset([first, second])


def test_valid_video_frame_without_detected_keypoints_is_kept_as_zero_observation():
    sample = make_sample("missed_detection", 3, 0)
    sample.graph.frame_mask[1] = True
    sample.graph.node_mask[1] = False
    sample.validate()

    dataset = TemporalPyGDataset([sample])
    batch = next(iter(make_temporal_dataloader(dataset, batch_size=1)))
    model = make_model()
    captured = {}

    def capture_sequence(_module, args):
        captured["sequence"] = args[0].detach().clone()

    hook = model.temporal_encoder.register_forward_pre_hook(capture_sequence)
    logits = model(batch)
    hook.remove()

    assert batch.frame_mask[0].tolist() == [True, True, True]
    assert not batch.node_mask[0, 1].any()
    assert captured["sequence"].shape[1] == 3
    assert torch.count_nonzero(captured["sequence"][:, 1, :]) == 0
    assert torch.isfinite(logits).all()


def test_unobserved_frame_is_excluded_from_gru_sequence():
    sample = make_sample("unobserved_frame", 3, 0)
    sample.graph.frame_mask[1] = False
    sample.graph.node_mask[1] = True
    sample.validate()

    dataset = TemporalPyGDataset([sample])
    batch = next(iter(make_temporal_dataloader(dataset, batch_size=1)))
    model = make_model()
    captured = {}

    def capture_sequence(_module, args):
        captured["sequence"] = args[0].detach().clone()

    hook = model.temporal_encoder.register_forward_pre_hook(capture_sequence)
    logits = model(batch)
    hook.remove()

    assert batch.frame_mask[0].tolist() == [True, False, True]
    assert not batch.node_mask[0, 1].any()
    assert captured["sequence"].shape[1] == 2
    assert torch.isfinite(logits).all()
