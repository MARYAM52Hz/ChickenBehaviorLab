from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from chicken_behavior_lab.experiments.manifest import ExperimentManifest
from chicken_behavior_lab.experiments.temporal_experiment import (
    TemporalExperiment,
    TemporalExperimentConfig,
)
from chicken_behavior_lab.io.manifest_io import ExperimentManifestIO


def _make_experiment(tmp_path: Path) -> tuple[TemporalExperiment, ExperimentManifest]:
    experiment = TemporalExperiment(
        config=TemporalExperimentConfig(),
        model=torch.nn.Linear(1, 1),
        model_config={"model_type": "integration-test"},
    )

    train = SimpleNamespace(
        sample_id="train-1",
        metadata={"video_id": "video-train"},
    )
    validation = SimpleNamespace(
        sample_id="validation-1",
        metadata={"video_id": "video-validation"},
    )
    test = SimpleNamespace(
        sample_id="test-1",
        metadata={"video_id": "video-test"},
    )
    diagnostics = SimpleNamespace(to_dict=lambda: {"group_leakage": False})

    experiment._prepared_data = SimpleNamespace(
        train_samples=[train],
        validation_samples=[validation],
        test_samples=[test],
        label_mapping={"feeding": 0},
        split_diagnostics=diagnostics,
    )

    manifest = ExperimentManifest(
        experiment_name="run-save-integration",
        created_at_utc="2026-12-27T00:00:00+00:00",
        experiment_config={"training_seed": 42},
        model_config={"model_type": "integration-test"},
        label_mapping={"feeding": 0},
        environment={"python_version": "test"},
        dataset_fingerprint="dataset-fingerprint",
        sample_id_fingerprint="sample-id-fingerprint",
        split_diagnostics={"group_leakage": False},
        split_sample_ids={
            "train": ["train-1"],
            "validation": ["validation-1"],
            "test": ["test-1"],
        },
        split_group_ids={
            "train": ["video-train"],
            "validation": ["video-validation"],
            "test": ["video-test"],
        },
        reproducibility={"training_seed": 42},
    )
    experiment.create_manifest = lambda **kwargs: manifest
    return experiment, manifest


def _result() -> SimpleNamespace:
    return SimpleNamespace(
        history=[{"epoch": 1, "train_loss": 0.4}],
        test_metrics={"accuracy": 0.5},
        label_mapping={"feeding": 0},
        num_train_samples=1,
        num_validation_samples=1,
        num_test_samples=2,
        num_train_sequences=1,
        num_validation_sequences=1,
        num_test_sequences=2,
        checkpoint_path=None,
        model_type="integration-test",
        model_dimensions={"num_nodes": 2},
        split_groups={
            "train": ["video-train"],
            "validation": ["video-validation"],
            "test": ["video-test"],
        },
        split_diagnostics={"group_leakage": False},
        prediction_records=[
            {
                "sample_id": "test-1",
                "true_index": 0,
                "predicted_index": 0,
            },
            {
                "sample_id": "test-2",
                "true_index": 0,
                "predicted_index": 1,
            },
        ],
    )


def test_run_and_save_persists_and_cross_checks_real_artifacts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    experiment, manifest = _make_experiment(tmp_path)
    monkeypatch.setattr(
        experiment,
        "train_and_evaluate",
        lambda data: _result(),
    )

    result, run_dir = experiment.run_and_save(
        experiment_name="run-save-integration",
        output_root=tmp_path,
    )

    expected_files = {
        "experiment_config.json",
        "model_config.json",
        "split_manifest.json",
        ExperimentManifestIO.FILENAME,
        "training_history.json",
        "test_metrics.json",
        "prediction_errors.json",
        "predictions.json",
        "summary.json",
        "run_status.json",
    }
    assert expected_files.issubset({path.name for path in run_dir.iterdir()})

    loaded_manifest = ExperimentManifestIO.load(
        run_dir / ExperimentManifestIO.FILENAME
    )
    assert loaded_manifest.to_dict() == manifest.to_dict()

    split_manifest = json.loads((run_dir / "split_manifest.json").read_text())
    assert split_manifest["split_sample_ids"] == {
        "train": ["train-1"],
        "validation": ["validation-1"],
        "test": ["test-1"],
    }

    predictions = json.loads((run_dir / "predictions.json").read_text())
    errors = json.loads((run_dir / "prediction_errors.json").read_text())
    metrics = json.loads((run_dir / "test_metrics.json").read_text())
    summary = json.loads((run_dir / "summary.json").read_text())
    status = json.loads((run_dir / "run_status.json").read_text())

    assert predictions["num_predictions"] == len(result.prediction_records)
    assert len(predictions["predictions"]) == len(result.prediction_records)
    assert errors["num_prediction_records"] == len(result.prediction_records)
    assert errors["num_errors"] == 1
    assert len(errors["errors"]) == 1
    assert metrics == result.test_metrics
    assert summary["num_test_predictions"] == len(result.prediction_records)
    assert summary["num_prediction_errors"] == errors["num_errors"]
    assert status["status"] == "completed"
    assert "finished_at_utc" in status
    assert not (run_dir / "error.json").exists()
    assert experiment._experiment_identity is None


def test_run_and_save_records_real_failure_artifacts_and_clears_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    experiment, _ = _make_experiment(tmp_path)

    def fail_training(data):
        assert experiment._experiment_identity is not None
        raise RuntimeError("controlled integration failure")

    monkeypatch.setattr(experiment, "train_and_evaluate", fail_training)

    with pytest.raises(RuntimeError, match="controlled integration failure"):
        experiment.run_and_save(
            experiment_name="run-save-failure",
            output_root=tmp_path,
        )

    run_dirs = list(tmp_path.glob("run-save-failure_*"))
    assert len(run_dirs) == 1
    run_dir = run_dirs[0]

    error = json.loads((run_dir / "error.json").read_text())
    status = json.loads((run_dir / "run_status.json").read_text())

    assert error["exception_type"] == "RuntimeError"
    assert error["message"] == "controlled integration failure"
    assert "controlled integration failure" in error["traceback"]
    assert status["status"] == "failed"
    assert status["error"] == error
    assert "finished_at_utc" in status
    assert experiment._experiment_identity is None
