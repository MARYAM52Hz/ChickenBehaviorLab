
import json
from types import SimpleNamespace

import pytest

from chicken_behavior_lab.experiments import manifest as manifest_module

from chicken_behavior_lab.dataset.sample import GraphSample
from chicken_behavior_lab.graph.graph import TemporalSkeletonGraph
from chicken_behavior_lab.experiments.manifest import (
    ExperimentManifest,
    fingerprint_samples,
)
from chicken_behavior_lab.io.manifest_io import ExperimentManifestIO


def make_sample(
    sample_id: str,
    behavior_id: str = "feeding",
    video_id: str | None = None,
) -> GraphSample:
    graph = TemporalSkeletonGraph(
        node_features=[
            [0.0, 0.0, 1.0, 0.0],
            [1.0, 0.0, 1.0, 0.0],
            [2.0, 0.0, 1.0, 0.0],
        ],
        edge_index=[[0, 1], [1, 2]],
        edge_features=[[1.0], [1.0]],
    )

    return GraphSample(
        graph=graph,
        label=0,
        behavior_id=behavior_id,
        sample_id=sample_id,
        metadata={
            "video_id": video_id or f"video_{sample_id}",
            "track_id": 1,
            "start_frame": 0,
            "end_frame": 10,
        },
    )


def make_manifest(
    *,
    seed: int | None = 42,
    split_seed: int | None = None,
    training_seed: int | None = None,
) -> ExperimentManifest:
    train = [
        make_sample("train_1", "feeding"),
        make_sample("train_2", "walking"),
    ]
    validation = [make_sample("validation_1", "feeding")]
    test = [make_sample("test_1", "walking")]

    return ExperimentManifest.create(
        experiment_name="temporal_baseline",
        experiment_config={
            "sequence_length": 16,
            "sequence_stride": 4,
        },
        model_config={
            "spatial_hidden_dim": 64,
            "temporal_hidden_dim": 64,
        },
        label_mapping={"feeding": 0, "walking": 1},
        train_samples=train,
        validation_samples=validation,
        test_samples=test,
        split_diagnostics={
            "is_valid": True,
            "has_group_leakage": False,
        },
        split_group_ids={
            "train": ["video_train_1", "video_train_2"],
            "validation": ["video_validation_1"],
            "test": ["video_test_1"],
        },
        seed=seed,
        split_seed=split_seed,
        training_seed=training_seed,
    )


def test_fingerprint_is_stable():
    samples = [
        make_sample("sample_1", "feeding"),
        make_sample("sample_2", "walking"),
    ]

    assert fingerprint_samples(samples) == fingerprint_samples(samples)


def test_fingerprint_changes_when_graph_features_change():
    first = make_sample("sample_1", "feeding")
    second = make_sample("sample_1", "feeding")

    second.graph.node_features[0][0] = 99.0

    assert fingerprint_samples([first]) != fingerprint_samples([second])


@pytest.mark.parametrize(
    ("mask_name", "valid_mask", "changed_mask"),
    [
        (
            "frame_mask",
            [True, True, True],
            [True, False, True],
        ),
        (
            "node_mask",
            [
                [True, True, True],
                [True, True, True],
                [True, True, True],
            ],
            [
                [True, True, True],
                [True, False, True],
                [True, True, True],
            ],
        ),
    ],
    ids=["frame-mask", "node-mask"],
)
def test_fingerprint_changes_when_temporal_masks_change(
    mask_name: str,
    valid_mask: list,
    changed_mask: list,
):
    first = make_sample("sample_1", "feeding")
    second = make_sample("sample_1", "feeding")

    setattr(first.graph, mask_name, valid_mask)
    setattr(second.graph, mask_name, changed_mask)

    assert fingerprint_samples([first]) != fingerprint_samples([second])


def test_manifest_round_trip(tmp_path):
    manifest = make_manifest()

    saved_path = ExperimentManifestIO.save(manifest, tmp_path)
    loaded = ExperimentManifestIO.load(saved_path)

    assert saved_path.name == "experiment_manifest.json"
    assert loaded.experiment_name == manifest.experiment_name
    assert loaded.label_mapping == manifest.label_mapping
    assert loaded.dataset_fingerprint == manifest.dataset_fingerprint
    assert loaded.split_sample_ids == manifest.split_sample_ids


def test_manifest_json_is_valid(tmp_path):
    manifest = make_manifest()
    path = ExperimentManifestIO.save(manifest, tmp_path)

    with path.open("r", encoding="utf-8") as file:
        payload = json.load(file)

    assert payload["schema_version"] == 1
    assert payload["reproducibility"]["seed"] == 42


@pytest.mark.parametrize("schema_version", [0, -1])
def test_manifest_rejects_schema_versions_below_supported_range(schema_version):
    manifest = make_manifest()
    manifest.schema_version = schema_version

    with pytest.raises(ValueError, match="schema_version must be >= 1"):
        manifest.validate()


@pytest.mark.parametrize("schema_version", [2, 3, 999])
def test_manifest_rejects_unsupported_future_schema_versions(schema_version):
    manifest = make_manifest()
    manifest.schema_version = schema_version

    with pytest.raises(ValueError, match="Unsupported schema_version"):
        manifest.validate()


@pytest.mark.parametrize("schema_version", [True, 1.0, "1", None])
def test_manifest_rejects_non_integer_schema_versions(schema_version):
    manifest = make_manifest()
    manifest.schema_version = schema_version

    with pytest.raises(TypeError, match="schema_version must be an integer"):
        manifest.validate()


def test_manifest_records_independent_split_and_training_seeds():
    manifest = make_manifest(
        seed=None,
        split_seed=13,
        training_seed=29,
    )

    assert manifest.schema_version == 1
    assert manifest.reproducibility["split_seed"] == 13
    assert manifest.reproducibility["training_seed"] == 29
    assert manifest.reproducibility["seed"] == 29

    changed_split = make_manifest(
        seed=None,
        split_seed=17,
        training_seed=29,
    )
    changed_training = make_manifest(
        seed=None,
        split_seed=13,
        training_seed=31,
    )

    assert (
        changed_split.reproducibility["split_seed"]
        != manifest.reproducibility["split_seed"]
    )
    assert (
        changed_split.reproducibility["training_seed"]
        == manifest.reproducibility["training_seed"]
    )
    assert (
        changed_training.reproducibility["split_seed"]
        == manifest.reproducibility["split_seed"]
    )
    assert (
        changed_training.reproducibility["training_seed"]
        != manifest.reproducibility["training_seed"]
    )


def test_manifest_loads_legacy_reproducibility_payload():
    manifest = make_manifest()
    payload = manifest.to_dict()
    payload["reproducibility"].pop("training_seed", None)
    payload["reproducibility"].pop("split_seed", None)

    loaded = ExperimentManifest.from_dict(payload)

    assert loaded.schema_version == 1
    assert loaded.reproducibility["seed"] == 42
    assert "training_seed" not in loaded.reproducibility
    assert "split_seed" not in loaded.reproducibility


def test_manifest_rejects_overlapping_sample_ids():
    train = [make_sample("duplicate", "feeding", "video_a")]
    validation = [make_sample("duplicate", "feeding", "video_b")]
    test = [make_sample("test_1", "feeding", "video_c")]

    with pytest.raises(ValueError, match="overlap"):
        ExperimentManifest.create(
            experiment_name="invalid_split",
            experiment_config={"sequence_length": 16},
            model_config={"hidden_dim": 64},
            label_mapping={"feeding": 0},
            train_samples=train,
            validation_samples=validation,
            test_samples=test,
            split_diagnostics={"is_valid": False},
            seed=42,
        )


def test_manifest_rejects_duplicate_label_indices():
    manifest = make_manifest()
    manifest.label_mapping = {"feeding": 0, "walking": 0}

    with pytest.raises(ValueError, match="unique"):
        manifest.validate()



def test_collect_environment_records_runtime_and_package_provenance(monkeypatch):
    def fake_version(distribution: str) -> str:
        if distribution == "torch-geometric":
            raise manifest_module.importlib_metadata.PackageNotFoundError(
                distribution
            )
        return "9.8.7"

    monkeypatch.setattr(
        manifest_module.importlib_metadata,
        "version",
        fake_version,
    )
    monkeypatch.setattr(
        manifest_module,
        "_collect_git_metadata",
        lambda: {
            "git_commit": "abc123",
            "git_dirty": False,
            "git_revision_source": "git",
        },
    )
    monkeypatch.setattr(
        manifest_module.torch.cuda,
        "is_available",
        lambda: False,
    )

    environment = manifest_module.collect_environment()

    assert environment["python_version"]
    assert environment["machine"]
    assert environment["installed_packages"]["numpy"] == "9.8.7"
    assert "torch-geometric" not in environment["installed_packages"]
    assert environment["git_commit"] == "abc123"
    assert environment["git_dirty"] is False
    assert environment["cuda_available"] is False
    assert environment["gpu_names"] == []


def test_collect_git_metadata_records_revision_and_dirty_state(monkeypatch):
    responses = iter(
        [
            SimpleNamespace(returncode=0, stdout="abc123\n"),
            SimpleNamespace(returncode=0, stdout=" M tracked.py\n"),
        ]
    )
    monkeypatch.setattr(
        manifest_module.subprocess,
        "run",
        lambda *args, **kwargs: next(responses),
    )
    monkeypatch.setenv("GITHUB_SHA", "ignored-ci-sha")

    metadata = manifest_module._collect_git_metadata()

    assert metadata == {
        "git_commit": "abc123",
        "git_dirty": True,
        "git_revision_source": "git",
    }


def test_collect_git_metadata_falls_back_to_github_sha(monkeypatch):
    def unavailable_git(*args, **kwargs):
        raise FileNotFoundError("git executable unavailable")

    monkeypatch.setattr(manifest_module.subprocess, "run", unavailable_git)
    monkeypatch.setenv("GITHUB_SHA", "ci-commit-sha")

    metadata = manifest_module._collect_git_metadata()

    assert metadata == {
        "git_commit": "ci-commit-sha",
        "git_dirty": None,
        "git_revision_source": "github_actions",
    }



def test_collect_environment_tolerates_unavailable_cuda_driver(monkeypatch):
    def unavailable_device_count():
        raise RuntimeError("CUDA driver unavailable")

    monkeypatch.setattr(manifest_module.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        manifest_module.torch.cuda,
        "device_count",
        unavailable_device_count,
    )
    monkeypatch.setattr(
        manifest_module,
        "_collect_git_metadata",
        lambda: {
            "git_commit": None,
            "git_dirty": None,
            "git_revision_source": None,
        },
    )

    environment = manifest_module.collect_environment()

    assert environment["cuda_available"] is True
    assert environment["device_count"] == 0
    assert environment["gpu_names"] == []



def test_collect_git_metadata_records_clean_worktree(monkeypatch):
    responses = iter(
        [
            SimpleNamespace(returncode=0, stdout="clean-sha\n"),
            SimpleNamespace(returncode=0, stdout=""),
        ]
    )
    monkeypatch.setattr(
        manifest_module.subprocess,
        "run",
        lambda *args, **kwargs: next(responses),
    )
    monkeypatch.delenv("GITHUB_SHA", raising=False)

    metadata = manifest_module._collect_git_metadata()

    assert metadata == {
        "git_commit": "clean-sha",
        "git_dirty": False,
        "git_revision_source": "git",
    }
