from __future__ import annotations

from dataclasses import asdict, is_dataclass
import os
from pathlib import Path
import tempfile
from typing import Any

import torch


CHECKPOINT_FORMAT_VERSION = 1


class CheckpointManager:
    """
    Save and load complete training checkpoints.

    The checkpoint contains:
        - model state
        - optimizer state
        - scheduler state
        - epoch
        - model configuration
        - label mapping
        - training/validation metrics
        - arbitrary metadata
    """

    def __init__(
        self,
        directory: str | Path,
        filename: str = "checkpoint.pt",
    ) -> None:
        self.directory = Path(directory)
        self.filename = filename

        if not self.filename.endswith(".pt"):
            raise ValueError("Checkpoint filename must end with '.pt'.")

        self.directory.mkdir(parents=True, exist_ok=True)

    @property
    def path(self) -> Path:
        return self.directory / self.filename

    def save(
        self,
        *,
        model: torch.nn.Module,
        epoch: int,
        model_config: Any | None = None,
        optimizer: torch.optim.Optimizer | None = None,
        scheduler: Any | None = None,
        label_mapping: dict[str, int] | None = None,
        best_metric: float | None = None,
        train_metrics: dict[str, Any] | None = None,
        val_metrics: dict[str, Any] | None = None,
        training_config: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        experiment_identity: dict[str, Any] | None = None,
        path: str | Path | None = None,
    ) -> Path:
        if epoch < 0:
            raise ValueError("epoch must be >= 0.")

        checkpoint_path = (
            Path(path)
            if path is not None
            else self.path
        )

        checkpoint_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        checkpoint = {
            "format_version": CHECKPOINT_FORMAT_VERSION,
            "epoch": int(epoch),
            "model_type": self._infer_model_type(model),
            "model_config": self._serialize_config(model_config),
            "label_mapping": (
                dict(label_mapping)
                if label_mapping is not None
                else None
            ),
            # Backward-compatible name retained for older experiment scripts.
            "label_to_index": (
                dict(label_mapping)
                if label_mapping is not None
                else None
            ),
            "training_config": dict(training_config or {}),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": (
                optimizer.state_dict()
                if optimizer is not None
                else None
            ),
            "scheduler_state_dict": (
                scheduler.state_dict()
                if scheduler is not None
                else None
            ),
            "best_metric": (
                float(best_metric)
                if best_metric is not None
                else None
            ),
            "train_metrics": dict(train_metrics or {}),
            "val_metrics": dict(val_metrics or {}),
            "metadata": dict(metadata or {}),
            "experiment_identity": (
                dict(experiment_identity)
                if experiment_identity is not None
                else None
            ),
        }

        self._validate_checkpoint(checkpoint)

        # Write to a temporary file in the destination directory so that
        # os.replace() is an atomic same-filesystem replacement.
        file_descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{checkpoint_path.name}.",
            suffix=".tmp",
            dir=checkpoint_path.parent,
        )
        temporary_path = Path(temporary_name)

        try:
            with os.fdopen(file_descriptor, "wb") as temporary_file:
                torch.save(checkpoint, temporary_file)
                temporary_file.flush()
                os.fsync(temporary_file.fileno())

            os.replace(temporary_path, checkpoint_path)
        except BaseException:
            # If fdopen itself fails, the descriptor may still be open.
            try:
                os.close(file_descriptor)
            except OSError:
                pass
            temporary_path.unlink(missing_ok=True)
            raise

        return checkpoint_path

    def load(
        self,
        path: str | Path | None = None,
        *,
        map_location: str | torch.device = "cpu",
    ) -> dict[str, Any]:
        checkpoint_path = (
            Path(path)
            if path is not None
            else self.path
        )

        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint_path}"
            )

        checkpoint = torch.load(
            checkpoint_path,
            map_location=map_location,
        )

        if not isinstance(checkpoint, dict):
            raise TypeError(
                "Checkpoint must contain a dictionary."
            )

        self._validate_checkpoint(checkpoint)

        return checkpoint

    def restore(
        self,
        checkpoint: dict[str, Any],
        *,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer | None = None,
        scheduler: Any | None = None,
        strict: bool = True,
    ) -> int:
        self._validate_checkpoint(checkpoint)

        model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=strict,
        )

        optimizer_state = checkpoint.get(
            "optimizer_state_dict"
        )

        if (
            optimizer is not None
            and optimizer_state is not None
        ):
            optimizer.load_state_dict(
                optimizer_state
            )

        scheduler_state = checkpoint.get(
            "scheduler_state_dict"
        )

        if (
            scheduler is not None
            and scheduler_state is not None
        ):
            scheduler.load_state_dict(
                scheduler_state
            )

        return int(checkpoint["epoch"])

    @staticmethod
    def _serialize_config(config: Any | None) -> Any:
        if config is None:
            return None

        if is_dataclass(config):
            return asdict(config)

        if isinstance(config, dict):
            return dict(config)

        if hasattr(config, "to_dict"):
            return dict(config.to_dict())

        raise TypeError(
            "model_config must be a dataclass, dictionary, "
            "or provide a to_dict() method."
        )

    @staticmethod
    def _infer_model_type(
        model: torch.nn.Module,
    ) -> str | None:
        if hasattr(model, "model_type"):
            return str(model.model_type)

        class_name = model.__class__.__name__

        if class_name == "TemporalBehaviorGNN":
            return "temporal"

        if class_name == "ChickenBehaviorGNN":
            return "baseline"

        return None

    @staticmethod
    def _validate_checkpoint(
        checkpoint: dict[str, Any],
    ) -> None:
        required_keys = {
            "format_version",
            "epoch",
            "model_state_dict",
        }

        missing = required_keys.difference(
            checkpoint.keys()
        )

        if missing:
            raise ValueError(
                "Checkpoint is missing required fields: "
                f"{sorted(missing)}"
            )

        version = checkpoint["format_version"]

        if version != CHECKPOINT_FORMAT_VERSION:
            raise ValueError(
                "Unsupported checkpoint format version: "
                f"{version}. Expected "
                f"{CHECKPOINT_FORMAT_VERSION}."
            )

        if not isinstance(
            checkpoint["epoch"],
            int,
        ) or isinstance(checkpoint["epoch"], bool):
            raise TypeError(
                "Checkpoint epoch must be an integer."
            )

        identity = checkpoint.get("experiment_identity")
        if identity is not None:
            required_identity_fields = {
                "schema_version",
                "run_id",
                "manifest_sha256",
                "dataset_fingerprint",
                "sample_id_fingerprint",
            }
            if not isinstance(identity, dict):
                raise TypeError("experiment_identity must be a dictionary or None.")
            missing_identity_fields = required_identity_fields.difference(identity)
            if missing_identity_fields:
                raise ValueError(
                    "experiment_identity is missing fields: "
                    f"{sorted(missing_identity_fields)}"
                )
            if (
                isinstance(identity["schema_version"], bool)
                or not isinstance(identity["schema_version"], int)
                or identity["schema_version"] != 1
            ):
                raise ValueError("Unsupported experiment identity schema version.")
            for field_name in required_identity_fields - {"schema_version"}:
                value = identity[field_name]
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(
                        f"experiment_identity.{field_name} must be a non-empty string."
                    )


def save_checkpoint(
    *,
    path: str | Path,
    model: torch.nn.Module,
    model_config: Any | None = None,
    training_config: dict[str, Any] | None = None,
    label_to_index: dict[str, int] | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
    epoch: int = 0,
    best_metric: float | None = None,
    metadata: dict[str, Any] | None = None,
    experiment_identity: dict[str, Any] | None = None,
) -> Path:
    """Save a checkpoint using the convenience API used by experiment scripts."""
    target = Path(path)
    manager = CheckpointManager(
        directory=target.parent,
        filename=target.name,
    )
    return manager.save(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        epoch=epoch,
        model_config=model_config,
        label_mapping=label_to_index,
        training_config=training_config,
        best_metric=best_metric,
        metadata=metadata,
        experiment_identity=experiment_identity,
    )


def load_checkpoint(
    path: str | Path,
    *,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """
    Backward-compatible convenience function.
    """
    manager = CheckpointManager(
        directory=Path(path).parent,
        filename=Path(path).name,
    )

    return manager.load(
        map_location=map_location,
    )
