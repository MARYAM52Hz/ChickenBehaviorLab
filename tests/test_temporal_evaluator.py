from __future__ import annotations

import torch

from torch_geometric.data import Batch, Data

from chicken_behavior_lab.dataset.temporal_batch import (
    TemporalBatch,
)

from chicken_behavior_lab.training.temporal_evaluator import (
    TemporalEvaluator,
)


class DummyTemporalModel(torch.nn.Module):
    """
    Minimal deterministic model used only for testing
    the evaluator.
    """

    def forward(
        self,
        batch: TemporalBatch,
    ) -> torch.Tensor:
        batch_size = batch.batch_size

        logits = torch.zeros(
            batch_size,
            3,
            device=batch.x.device,
        )

        # Always predict class 0.
        logits[:, 0] = 5.0

        return logits


def make_batch() -> TemporalBatch:
    edge_index = torch.tensor(
        [[0, 1], [1, 2]],
        dtype=torch.long,
    )
    frame_batches = [
        Batch.from_data_list([
            Data(x=torch.randn(13, 8), edge_index=edge_index),
            Data(x=torch.randn(13, 8), edge_index=edge_index),
        ])
        for _ in range(4)
    ]
    return TemporalBatch(
        x=torch.randn(
            2,
            4,
            13,
            8,
        ),
        edge_index=edge_index,
        edge_attr=None,
        y=torch.tensor(
            [0, 1],
            dtype=torch.long,
        ),
        sample_id=[
            "sample_001",
            "sample_002",
        ],
        video_id=[
            "video_001",
            "video_001",
        ],
        track_id=["track_10", "track_10"],
        start_frame=torch.tensor(
            [100, 104],
            dtype=torch.long,
        ),
        end_frame=torch.tensor(
            [103, 107],
            dtype=torch.long,
        ),
        behavior_id=[
            "feeding",
            "walking",
        ],
        frame_batches=frame_batches,
        frame_mask=torch.ones((2, 4), dtype=torch.bool),
        node_mask=torch.ones((2, 4, 13), dtype=torch.bool),
        edge_mask=torch.ones((2, 4, 2), dtype=torch.bool),
    )


def test_temporal_evaluator() -> None:
    model = DummyTemporalModel()

    evaluator = TemporalEvaluator(
        model=model,
        device="cpu",
        index_to_label={
            0: "feeding",
            1: "walking",
            2: "standing",
        },
    )

    class DummyLoader:
        def __iter__(self):
            yield make_batch()

    result = evaluator.evaluate(
        DummyLoader()
    )

    assert result.y_true == [0, 1]
    assert result.y_pred == [0, 0]

    assert result.metrics["num_samples"] == 2

    assert result.metrics["accuracy"] == 0.5

    assert len(
        result.prediction_records
    ) == 2

    first = result.prediction_records[0]

    assert first.sample_id == "sample_001"
    assert first.video_id == "video_001"
    assert first.track_id == "track_10"
    assert first.start_frame == 100
    assert first.end_frame == 103

    assert first.true_index == 0
    assert first.predicted_index == 0


def test_temporal_evaluator_confusion_matrix() -> None:
    model = DummyTemporalModel()

    evaluator = TemporalEvaluator(
        model=model,
        device="cpu",
        index_to_label={
            0: "feeding",
            1: "walking",
            2: "standing",
        },
    )

    class DummyLoader:
        def __iter__(self):
            yield make_batch()

    result = evaluator.evaluate(
        DummyLoader()
    )

    confusion = result.metrics[
        "confusion_matrix"
    ]

    assert confusion == [
        [1, 0, 0],
        [1, 0, 0],
        [0, 0, 0],
    ]


def test_temporal_evaluator_label_names() -> None:
    model = DummyTemporalModel()

    evaluator = TemporalEvaluator(
        model=model,
        device="cpu",
        index_to_label={
            0: "feeding",
            1: "walking",
            2: "standing",
        },
    )

    class DummyLoader:
        def __iter__(self):
            yield make_batch()

    result = evaluator.evaluate(
        DummyLoader()
    )

    assert result.metrics[
        "label_names"
    ] == [
        "feeding",
        "walking",
        "standing",
    ]

    assert result.metrics["labels"] == [0, 1, 2]
    assert result.metrics["macro_f1"] == 2 / 9
    assert result.metrics["support_per_class"] == [1, 1, 0]
    assert result.metrics["missing_true_classes"] == [2]
    assert result.metrics["per_class"] == [
        {
            "class_index": 0,
            "precision": 0.5,
            "recall": 1.0,
            "f1": 2 / 3,
            "support": 1,
            "class_name": "feeding",
        },
        {
            "class_index": 1,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "support": 1,
            "class_name": "walking",
        },
        {
            "class_index": 2,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "support": 0,
            "class_name": "standing",
        },
    ]



def test_temporal_evaluator_rejects_output_classes_missing_from_mapping() -> None:
    class UnknownClassModel(torch.nn.Module):
        def forward(self, batch: TemporalBatch) -> torch.Tensor:
            logits = torch.zeros(batch.batch_size, 3, device=batch.x.device)
            logits[:, 2] = 5.0
            return logits

    evaluator = TemporalEvaluator(
        model=UnknownClassModel(),
        device="cpu",
        index_to_label={0: "feeding", 1: "walking"},
    )

    class DummyLoader:
        def __iter__(self):
            yield make_batch()

    try:
        evaluator.evaluate(DummyLoader())
    except ValueError as exc:
        assert "class dimension must match" in str(exc)
    else:
        raise AssertionError("Expected output classes missing from the mapping to be rejected.")



def test_temporal_evaluator_rejects_duplicate_label_indices() -> None:
    try:
        TemporalEvaluator(
            model=DummyTemporalModel(),
            device="cpu",
            label_to_index={"feeding": 0, "walking": 0},
        )
    except ValueError as exc:
        assert "unique, contiguous" in str(exc)
    else:
        raise AssertionError("Expected duplicate class indices to be rejected.")



def test_temporal_evaluator_rejects_too_few_output_classes() -> None:
    class TwoClassModel(torch.nn.Module):
        def forward(self, batch: TemporalBatch) -> torch.Tensor:
            return torch.zeros(batch.batch_size, 2, device=batch.x.device)

    evaluator = TemporalEvaluator(
        model=TwoClassModel(),
        device="cpu",
        index_to_label={0: "feeding", 1: "walking", 2: "standing"},
    )

    class DummyLoader:
        def __iter__(self):
            yield make_batch()

    try:
        evaluator.evaluate(DummyLoader())
    except ValueError as exc:
        assert "class dimension must match" in str(exc)
    else:
        raise AssertionError("Expected mismatched output class count to be rejected.")


def test_temporal_evaluator_rejects_too_many_output_classes() -> None:
    class FourClassModel(torch.nn.Module):
        def forward(self, batch: TemporalBatch) -> torch.Tensor:
            return torch.zeros(batch.batch_size, 4, device=batch.x.device)

    evaluator = TemporalEvaluator(
        model=FourClassModel(),
        device="cpu",
        index_to_label={0: "feeding", 1: "walking", 2: "standing"},
    )

    class DummyLoader:
        def __iter__(self):
            yield make_batch()

    try:
        evaluator.evaluate(DummyLoader())
    except ValueError as exc:
        assert "class dimension must match" in str(exc)
    else:
        raise AssertionError("Expected extra output class to be rejected.")


def test_temporal_evaluator_rejects_output_batch_size_mismatch() -> None:
    class WrongBatchSizeModel(torch.nn.Module):
        def forward(self, batch: TemporalBatch) -> torch.Tensor:
            return torch.zeros(batch.batch_size + 1, 3, device=batch.x.device)

    evaluator = TemporalEvaluator(
        model=WrongBatchSizeModel(),
        device="cpu",
        index_to_label={0: "feeding", 1: "walking", 2: "standing"},
    )

    class DummyLoader:
        def __iter__(self):
            yield make_batch()

    try:
        evaluator.evaluate(DummyLoader())
    except ValueError as exc:
        assert "batch dimension must match" in str(exc)
    else:
        raise AssertionError("Expected mismatched output batch size to be rejected.")


def test_temporal_evaluator_rejects_target_outside_model_class_range() -> None:
    class TwoClassModel(torch.nn.Module):
        def forward(self, batch: TemporalBatch) -> torch.Tensor:
            return torch.zeros(batch.batch_size, 2, device=batch.x.device)

    batch = make_batch()
    batch.y = torch.tensor([0, 2], dtype=torch.long)

    evaluator = TemporalEvaluator(
        model=TwoClassModel(),
        device="cpu",
    )

    class DummyLoader:
        def __iter__(self):
            yield batch

    try:
        evaluator.evaluate(DummyLoader())
    except ValueError as exc:
        assert "targets must be within the model output class range" in str(exc)
    else:
        raise AssertionError("Expected out-of-range target to be rejected.")
