from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from chicken_behavior_lab.experiments import temporal_experiment as experiment_module
from chicken_behavior_lab.experiments.temporal_experiment import (
    TemporalExperiment,
    TemporalExperimentConfig,
)
from chicken_behavior_lab.io.manifest_io import ExperimentManifestIO
from chicken_behavior_lab.training.trainer import Trainer


class _FakeWriter:
    def __init__(self, root: str) -> None:
        self.root = Path(root)

    def create_experiment_directory(self, experiment_name: str) -> str:
        path = self.root / f"{experiment_name}_run-test"
        path.mkdir(parents=True)
        return str(path)

    def __getattr__(self, name: str):
        if name.startswith("save_"):
            return lambda *args, **kwargs: None
        raise AttributeError(name)


class _Manifest:
    dataset_fingerprint = "dataset-fingerprint"
    sample_id_fingerprint = "sample-fingerprint"

    def to_dict(self) -> dict[str, object]:
        return {
            "experiment_name": "identity-test",
            "dataset_fingerprint": self.dataset_fingerprint,
            "sample_id_fingerprint": self.sample_id_fingerprint,
            "configuration": {"seed": 17},
        }


def _make_experiment(tmp_path: Path, monkeypatch) -> tuple[TemporalExperiment, _Manifest]:
    experiment = TemporalExperiment(
        config=TemporalExperimentConfig(),
        model=torch.nn.Linear(1, 1),
        model_config={"model_type": "test-model"},
    )
    diagnostics = SimpleNamespace(to_dict=lambda: {})
    experiment._prepared_data = SimpleNamespace(
        train_samples=[SimpleNamespace(sample_id="train-1", metadata={"video_id": "v1"})],
        validation_samples=[SimpleNamespace(sample_id="validation-1", metadata={"video_id": "v2"})],
        test_samples=[SimpleNamespace(sample_id="test-1", metadata={"video_id": "v3"})],
        label_mapping={"feeding": 0},
        split_diagnostics=diagnostics,
    )
    manifest = _Manifest()

    monkeypatch.setattr(
        experiment_module,
        "ExperimentOutputWriter",
        lambda root: _FakeWriter(str(root)),
    )
    monkeypatch.setattr(experiment, "create_manifest", lambda **kwargs: manifest)
    monkeypatch.setattr(
        experiment,
        "save_manifest",
        lambda manifest, directory: Path(directory) / ExperimentManifestIO.FILENAME,
    )
    return experiment, manifest


def _result() -> SimpleNamespace:
    return SimpleNamespace(
        history=[],
        test_metrics={},
        label_mapping={"feeding": 0},
        num_train_samples=1,
        num_validation_samples=1,
        num_test_samples=1,
        num_train_sequences=1,
        num_validation_sequences=1,
        num_test_sequences=1,
        checkpoint_path=None,
        model_type="test-model",
        model_dimensions={},
        split_groups={"train": ["v1"], "validation": ["v2"], "test": ["v3"]},
        split_diagnostics={},
        prediction_records=[],
    )


def test_run_and_save_clears_identity_and_binds_checkpoint_to_manifest(
    tmp_path: Path,
    monkeypatch,
) -> None:
    experiment, manifest = _make_experiment(tmp_path, monkeypatch)
    captured_identity: dict[str, object] = {}
    captured_trainer: Trainer | None = None

    def fake_train_and_evaluate(data):
        nonlocal captured_trainer
        identity = experiment._experiment_identity
        assert identity is not None
        captured_identity.update(identity)
        captured_trainer = Trainer(
            model=experiment.model,
            optimizer=torch.optim.SGD(experiment.model.parameters(), lr=1e-3),
            criterion=torch.nn.CrossEntropyLoss(),
            device="cpu",
            checkpoint_dir=tmp_path / "captured-checkpoints",
            experiment_identity=identity,
        )
        captured_trainer.save_checkpoint(epoch=1)
        return _result()

    monkeypatch.setattr(experiment, "train_and_evaluate", fake_train_and_evaluate)

    _, run_dir = experiment.run_and_save(
        experiment_name="identity-test",
        output_root=tmp_path,
    )

    canonical_manifest = json.dumps(
        manifest.to_dict(),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    assert captured_trainer is not None
    checkpoint_identity = captured_trainer.checkpoint_manager.load()["experiment_identity"]

    assert captured_identity["run_id"] == run_dir.name
    assert captured_identity["manifest_sha256"] == hashlib.sha256(canonical_manifest).hexdigest()
    assert captured_identity["dataset_fingerprint"] == manifest.dataset_fingerprint
    assert captured_identity["sample_id_fingerprint"] == manifest.sample_id_fingerprint
    assert checkpoint_identity == captured_identity
    assert experiment._experiment_identity is None


def test_run_and_save_clears_identity_when_training_raises(
    tmp_path: Path,
    monkeypatch,
) -> None:
    experiment, _ = _make_experiment(tmp_path, monkeypatch)

    def fail_training(data):
        assert experiment._experiment_identity is not None
        raise RuntimeError("simulated training failure")

    monkeypatch.setattr(experiment, "train_and_evaluate", fail_training)

    with pytest.raises(RuntimeError, match="simulated training failure"):
        experiment.run_and_save(
            experiment_name="identity-failure",
            output_root=tmp_path,
        )

    assert experiment._experiment_identity is None
