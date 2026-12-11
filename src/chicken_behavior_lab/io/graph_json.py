from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from chicken_behavior_lab.dataset.sample import GraphSample
from chicken_behavior_lab.core.enums.keypoints import validate_keypoint_order
from chicken_behavior_lab.graph.graph import TemporalSkeletonGraph
from chicken_behavior_lab.features.edge_contract import (
    validate_declared_edge_contract,
    validate_binary_mask,
    validate_edge_index_input,
    validate_node_feature_array,
    validate_edge_feature_array,
)


class GraphJsonLoader:
    """
    Load GraphSample objects from JSON files.

    Supported input forms:

    1. A single GraphSample JSON object.
    2. An object containing a "samples" list.
    3. A directory containing multiple JSON files.
    """

    def load(
        self,
        path: str | Path,
    ) -> list[GraphSample]:
        path = Path(path)

        if not path.exists():
            raise FileNotFoundError(
                f"Graph input not found: {path}"
            )

        if path.is_dir():
            return self._load_directory(path)

        if path.suffix.lower() != ".json":
            raise ValueError(
                "Graph input must be a JSON file or "
                "a directory containing JSON files."
            )

        return self._load_file(path)

    def _load_directory(
        self,
        directory: Path,
    ) -> list[GraphSample]:
        files = sorted(
            directory.glob("*.json")
        )

        if not files:
            raise ValueError(
                f"No JSON graph files found in: {directory}"
            )

        samples: list[GraphSample] = []

        for path in files:
            samples.extend(
                self._load_file(path)
            )

        self._validate_unique_sample_ids(
            samples
        )

        return samples

    def _load_file(
        self,
        path: Path,
    ) -> list[GraphSample]:
        with path.open(
            "r",
            encoding="utf-8",
        ) as file:
            data = json.load(file)

        if not isinstance(data, dict):
            raise TypeError(
                f"Graph JSON must contain an object: {path}"
            )

        if "samples" in data:
            raw_samples = data["samples"]

            if not isinstance(
                raw_samples,
                list,
            ):
                raise TypeError(
                    "'samples' must be a list."
                )

            samples = [
                self._parse_sample(item)
                for item in raw_samples
            ]

        else:
            samples = [
                self._parse_sample(data)
            ]

        self._validate_unique_sample_ids(
            samples
        )

        return samples

    def _parse_sample(
        self,
        data: Any,
    ) -> GraphSample:
        if not isinstance(data, dict):
            raise TypeError(
                "Each graph sample must be a JSON object."
            )

        required_fields = {
            "sample_id",
            "label",
            "behavior_id",
            "graph",
        }

        missing = required_fields.difference(
            data.keys()
        )

        if missing:
            raise ValueError(
                "Graph sample is missing required fields: "
                f"{sorted(missing)}"
            )

        for field_name in ("sample_id", "behavior_id"):
            value = data[field_name]
            if not isinstance(value, str):
                raise TypeError(f"Graph sample {field_name} must be a string.")
            if not value.strip():
                raise ValueError(f"Graph sample {field_name} cannot be empty.")

        graph_data = data["graph"]

        if not isinstance(
            graph_data,
            dict,
        ):
            raise TypeError(
                "'graph' must be a JSON object."
            )

        required_graph_fields = {
            "node_features",
            "edge_index",
        }

        missing_graph = (
            required_graph_fields.difference(
                graph_data.keys()
            )
        )

        if missing_graph:
            raise ValueError(
                "Graph is missing required fields: "
                f"{sorted(missing_graph)}"
            )

        node_features = validate_node_feature_array(
            self._json_numeric_array(graph_data["node_features"], "node_features")
        )

        edge_index = validate_edge_index_input(graph_data["edge_index"])

        edge_feature_names = self._optional_string_sequence(
            graph_data.get("edge_feature_names"), "edge_feature_names"
        )
        node_feature_names = self._optional_string_sequence(
            graph_data.get("node_feature_names"), "node_feature_names"
        )
        keypoint_order = validate_keypoint_order(
            graph_data.get("keypoint_order"),
            num_nodes=node_features.shape[1],
        )
        if (
            node_feature_names is not None
            and len(node_feature_names) != node_features.shape[2]
        ):
            raise ValueError(
                "node_feature_names length must match node feature dimension."
            )
        if (
            keypoint_order is not None
            and len(keypoint_order) != node_features.shape[1]
        ):
            raise ValueError(
                "keypoint_order length must match the number of graph nodes."
            )

        edge_features = None

        if graph_data.get(
            "edge_features"
        ) is not None:
            edge_features = self._json_numeric_array(
                graph_data["edge_features"], "edge_features"
            ).astype(np.float32, copy=False)
            # JSON arrays with E=0 cannot encode the trailing feature
            # dimension; recover it from the declared channel names.
            if (
                edge_features.ndim == 2
                and edge_features.shape[1] == 0
                and edge_feature_names is not None
            ):
                edge_features = edge_features.reshape(
                    node_features.shape[0],
                    0,
                    len(edge_feature_names),
                )
            edge_features = validate_edge_feature_array(
                edge_features,
                temporal_length=node_features.shape[0],
                num_edges=edge_index.shape[1],
            )

        frame_mask = (
            validate_binary_mask(
                graph_data["frame_mask"],
                name="frame_mask",
                shape=(node_features.shape[0],),
            )
            if graph_data.get("frame_mask") is not None
            else None
        )
        node_mask = (
            validate_binary_mask(
                graph_data["node_mask"],
                name="node_mask",
                shape=node_features.shape[:2],
            )
            if graph_data.get("node_mask") is not None
            else None
        )
        validate_declared_edge_contract(
            node_features=node_features,
            edge_index=edge_index,
            edge_features=edge_features,
            edge_feature_names=edge_feature_names,
            node_feature_names=node_feature_names,
            frame_mask=frame_mask,
            node_mask=node_mask,
        )
        graph = TemporalSkeletonGraph(
            node_features=node_features,
            edge_index=edge_index,
            frame_mask=frame_mask,
            node_mask=node_mask,
            edge_features=edge_features,
            keypoint_types=keypoint_order,
            feature_names=node_feature_names,
        )

        raw_metadata = data.get("metadata")
        if raw_metadata is not None and not isinstance(raw_metadata, dict):
            raise TypeError("Graph sample metadata must be a JSON object or null.")
        metadata = dict(raw_metadata) if raw_metadata is not None else {}
        if node_feature_names is not None:
            metadata["node_feature_names"] = node_feature_names
        if keypoint_order is not None:
            metadata["keypoint_order"] = keypoint_order

        label = data["label"]
        if isinstance(label, bool) or not isinstance(label, int):
            raise TypeError(
                "Graph sample label must be a JSON integer, not a boolean."
            )

        sample = GraphSample(
            graph=graph,
            label=label,
            behavior_id=data["behavior_id"],
            sample_id=data["sample_id"],
            metadata=metadata or None,
        )

        sample.validate()

        return sample

    @staticmethod
    def _json_numeric_array(value: Any, name: str) -> np.ndarray:
        """Reject booleans and numeric strings before NumPy can coerce them."""
        def validate(item: Any) -> None:
            if isinstance(item, list):
                for child in item:
                    validate(child)
                return
            if isinstance(item, bool) or not isinstance(item, (int, float)):
                raise TypeError(f"{name} must contain only JSON numbers, not booleans or strings.")

        validate(value)
        try:
            return np.asarray(value)
        except (TypeError, ValueError) as exc:
            raise TypeError(f"{name} must be a rectangular numeric JSON array.") from exc

    @staticmethod
    def _optional_string_sequence(value: Any, name: str) -> tuple[str, ...] | None:
        if value is None:
            return None
        if not isinstance(value, list) or any(
            not isinstance(item, str) or not item.strip() for item in value
        ):
            raise TypeError(f"{name} must be a JSON array of non-empty strings.")
        if len(set(value)) != len(value):
            raise ValueError(f"{name} values must be unique.")
        return tuple(value)

    @staticmethod
    def _validate_unique_sample_ids(
        samples: list[GraphSample],
    ) -> None:
        sample_ids: set[str] = set()

        for sample in samples:
            if sample.sample_id in sample_ids:
                raise ValueError(
                    "Duplicate sample_id encountered: "
                    f"{sample.sample_id}"
                )

            sample_ids.add(
                sample.sample_id
            )


def load_graph_samples(
    path: str | Path,
) -> list[GraphSample]:
    """
    Convenience function for loading graph samples.
    """

    loader = GraphJsonLoader()

    return loader.load(path)
