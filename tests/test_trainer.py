from __future__ import annotations

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from chicken_behavior_lab.training.trainer import (
    Trainer,
)


class TinyClassifier(nn.Module):

    def __init__(self) -> None:
        super().__init__()

        self.model_type = "test"

        self.layer = nn.Linear(
            4,
            2,
        )

    def forward(
        self,
        batch,
    ):
        return self.layer(
            batch[0]
        )


def test_trainer_runs_one_epoch(
    tmp_path,
) -> None:

    x = torch.randn(
        12,
        4,
    )

    y = torch.randint(
        0,
        2,
        (12,),
    )

    dataset = TensorDataset(
        x,
        y,
    )

    loader = DataLoader(
        dataset,
        batch_size=4,
    )

    model = TinyClassifier()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=1e-3,
    )

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        criterion=nn.CrossEntropyLoss(),
        device="cpu",
        checkpoint_dir=tmp_path,
        label_mapping={
            "class_a": 0,
            "class_b": 1,
        },
    )

    history = trainer.fit(
        train_loader=loader,
        epochs=1,
    )

    assert len(
        history["train_loss"]
    ) == 1

    assert len(
        history["train_accuracy"]
    ) == 1



def test_trainer_rejects_checkpoint_label_mapping_mismatch(tmp_path) -> None:
    model = TinyClassifier()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        criterion=nn.CrossEntropyLoss(),
        device="cpu",
        checkpoint_dir=tmp_path,
        label_mapping={"class_a": 0, "class_b": 1},
    )
    trainer.checkpoint_manager.save(
        model=model,
        optimizer=optimizer,
        epoch=1,
        label_mapping={"class_a": 1, "class_b": 0},
    )

    try:
        trainer.load_checkpoint()
    except ValueError as exc:
        assert "does not match" in str(exc)
    else:
        raise AssertionError("Expected mismatched label mapping to be rejected.")


def test_trainer_restores_label_mapping_when_not_configured(tmp_path) -> None:
    model = TinyClassifier()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        criterion=nn.CrossEntropyLoss(),
        device="cpu",
        checkpoint_dir=tmp_path,
    )
    expected_mapping = {"class_a": 0, "class_b": 1}
    trainer.checkpoint_manager.save(
        model=model,
        optimizer=optimizer,
        epoch=2,
        label_mapping=expected_mapping,
    )

    assert trainer.load_checkpoint() == 2
    assert trainer.label_mapping == expected_mapping


def test_trainer_round_trips_experiment_checkpoint_metadata(tmp_path) -> None:
    x = torch.randn(12, 4)
    y = torch.randint(0, 2, (12,))
    loader = DataLoader(TensorDataset(x, y), batch_size=4)
    expected_metadata = {
        "motion_normalization": {
            "enabled": True,
            "fit_scope": "train_only",
            "keypoint_order": ["body_center", "left_hip", "right_hip"],
            "statistics": {
                "velocity_mean": [0.25, -0.5],
                "velocity_std": [1.5, 2.0],
                "acceleration_mean": [0.1, 0.2],
                "acceleration_std": [0.8, 0.9],
            },
        }
    }

    trainer_model = TinyClassifier()
    trainer = Trainer(
        model=trainer_model,
        optimizer=torch.optim.Adam(trainer_model.parameters(), lr=1e-3),
        criterion=nn.CrossEntropyLoss(),
        device="cpu",
        checkpoint_dir=tmp_path,
        label_mapping={"class_a": 0, "class_b": 1},
        checkpoint_metadata=expected_metadata,
    )
    trainer.fit(train_loader=loader, epochs=1)

    restored_model = TinyClassifier()
    restored = Trainer(
        model=restored_model,
        optimizer=torch.optim.Adam(restored_model.parameters(), lr=1e-3),
        criterion=nn.CrossEntropyLoss(),
        device="cpu",
        checkpoint_dir=tmp_path,
        label_mapping={"class_a": 0, "class_b": 1},
    )

    assert restored.load_checkpoint() == 1
    assert restored.loaded_experiment_metadata == expected_metadata

def test_trainer_does_not_commit_inferred_mapping_when_restore_fails(tmp_path, monkeypatch) -> None:
    model = TinyClassifier()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        criterion=nn.CrossEntropyLoss(),
        device="cpu",
        checkpoint_dir=tmp_path,
    )
    trainer.checkpoint_manager.save(
        model=model,
        optimizer=optimizer,
        epoch=3,
        label_mapping={"class_a": 0, "class_b": 1},
    )

    def fail_restore(*args, **kwargs):
        raise RuntimeError("simulated restore failure")

    monkeypatch.setattr(trainer.checkpoint_manager, "restore", fail_restore)
    try:
        trainer.load_checkpoint()
    except RuntimeError as exc:
        assert "simulated restore failure" in str(exc)
    else:
        raise AssertionError("Expected checkpoint restoration to fail.")

    assert trainer.label_mapping == {}

