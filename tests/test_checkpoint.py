from __future__ import annotations

import torch
from torch import nn

from chicken_behavior_lab.training.checkpoint import (
    CheckpointManager,
    load_checkpoint,
)


class TinyModel(nn.Module):

    def __init__(self) -> None:
        super().__init__()

        self.model_type = "test"

        self.layer = nn.Linear(
            4,
            3,
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        return self.layer(x)


def test_checkpoint_save_and_load(
    tmp_path,
) -> None:

    model = TinyModel()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=1e-3,
    )

    manager = CheckpointManager(
        tmp_path,
        "best.pt",
    )

    path = manager.save(
        model=model,
        optimizer=optimizer,
        epoch=4,
        model_config={
            "model_type": "temporal",
            "node_feature_dim": 8,
            "num_classes": 3,
        },
        label_mapping={
            "feeding": 0,
            "walking": 1,
            "standing": 2,
        },
        best_metric=0.87,
        train_metrics={
            "loss": 0.42,
        },
        val_metrics={
            "loss": 0.31,
            "accuracy": 0.87,
        },
    )

    assert path.exists()

    checkpoint = manager.load(
        path
    )

    assert checkpoint["epoch"] == 4

    assert checkpoint["model_type"] == "test"

    assert checkpoint["label_mapping"] == {
        "feeding": 0,
        "walking": 1,
        "standing": 2,
    }

    assert checkpoint["best_metric"] == 0.87


def test_checkpoint_restore(
    tmp_path,
) -> None:

    model = TinyModel()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=1e-3,
    )

    manager = CheckpointManager(
        tmp_path
    )

    manager.save(
        model=model,
        optimizer=optimizer,
        epoch=3,
    )

    restored_model = TinyModel()

    restored_optimizer = torch.optim.Adam(
        restored_model.parameters(),
        lr=1e-3,
    )

    checkpoint = manager.load()

    epoch = manager.restore(
        checkpoint,
        model=restored_model,
        optimizer=restored_optimizer,
    )

    assert epoch == 3


def test_load_checkpoint_function(
    tmp_path,
) -> None:

    model = TinyModel()

    manager = CheckpointManager(
        tmp_path,
        "model.pt",
    )

    manager.save(
        model=model,
        epoch=1,
    )

    checkpoint = load_checkpoint(
        tmp_path / "model.pt"
    )

    assert checkpoint["epoch"] == 1


def test_checkpoint_persists_experiment_identity(tmp_path) -> None:
    model = TinyModel()
    manager = CheckpointManager(tmp_path)
    identity = {
        "schema_version": 1,
        "run_id": "baseline_20261223T120000Z",
        "manifest_sha256": "a" * 64,
        "dataset_fingerprint": "b" * 64,
        "sample_id_fingerprint": "c" * 64,
    }

    manager.save(model=model, epoch=1, experiment_identity=identity)

    checkpoint = manager.load()
    assert checkpoint["experiment_identity"] == identity


def test_checkpoint_rejects_incomplete_experiment_identity(tmp_path) -> None:
    model = TinyModel()
    manager = CheckpointManager(tmp_path)

    try:
        manager.save(
            model=model,
            epoch=1,
            experiment_identity={"schema_version": 1, "run_id": "run"},
        )
        manager.load()
    except ValueError as exc:
        assert "missing fields" in str(exc)
    else:
        raise AssertionError("Expected incomplete experiment identity to be rejected.")


def test_checkpoint_save_preserves_existing_file_if_serialization_fails(
    tmp_path,
    monkeypatch,
) -> None:
    import chicken_behavior_lab.training.checkpoint as checkpoint_module

    model = TinyModel()
    manager = CheckpointManager(tmp_path, "protected.pt")
    original_path = manager.save(model=model, epoch=2)
    original_checkpoint = manager.load(original_path)

    def fail_after_partial_write(checkpoint, destination) -> None:
        destination.write(b"partial checkpoint data")
        raise OSError("simulated disk write failure")

    monkeypatch.setattr(
        checkpoint_module.torch,
        "save",
        fail_after_partial_write,
    )

    try:
        manager.save(model=model, epoch=9)
    except OSError as exc:
        assert "simulated disk write failure" in str(exc)
    else:
        raise AssertionError("Expected checkpoint serialization to fail.")

    # The previous checkpoint must remain intact and loadable.
    preserved_checkpoint = manager.load(original_path)
    assert preserved_checkpoint["epoch"] == original_checkpoint["epoch"] == 2

    # Failed writes must not leave temporary files behind.
    assert list(tmp_path.glob(".protected.pt.*.tmp")) == []


def test_checkpoint_save_atomically_replaces_existing_file(tmp_path) -> None:
    model = TinyModel()
    manager = CheckpointManager(tmp_path, "replace.pt")

    manager.save(model=model, epoch=1)
    manager.save(model=model, epoch=5)

    checkpoint = manager.load()
    assert checkpoint["epoch"] == 5
    assert list(tmp_path.glob(".replace.pt.*.tmp")) == []
