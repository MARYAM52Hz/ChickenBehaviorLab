from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from chicken_behavior_lab.graph.graph import TemporalSkeletonGraph
from chicken_behavior_lab.core.identifiers import normalize_track_id, normalize_video_id
from chicken_behavior_lab.core.enums.keypoints import validate_keypoint_order


@dataclass(slots=True)
class GraphSample:
    """
    One supervised graph-learning sample.

    A GraphSample contains:
    - the temporal skeleton graph,
    - the integer training label,
    - the canonical behavior ID,
    - a unique sample ID,
    - optional metadata describing the source sample.
    """

    graph: TemporalSkeletonGraph
    label: int
    behavior_id: str
    sample_id: str
    metadata: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.metadata is not None and isinstance(self.metadata, dict):
            self.metadata = dict(self.metadata)
            if self.metadata.get("track_id") is not None:
                self.metadata["track_id"] = normalize_track_id(self.metadata["track_id"])

    def validate(self) -> None:
        self.graph.validate()

        if isinstance(self.label, (bool, np.bool_)) or not isinstance(
            self.label, (int, np.integer)
        ):
            raise TypeError("label must be an integer, not a boolean.")

        if self.label < 0:
            raise ValueError("label cannot be negative.")

        if not isinstance(self.behavior_id, str):
            raise TypeError("behavior_id must be a string.")
        if not self.behavior_id.strip():
            raise ValueError("behavior_id cannot be empty.")

        if not isinstance(self.sample_id, str):
            raise TypeError("sample_id must be a string.")
        if not self.sample_id.strip():
            raise ValueError("sample_id cannot be empty.")

        if self.metadata is not None:
            if not isinstance(self.metadata, dict):
                raise TypeError(
                    "metadata must be a dictionary or None."
                )

            self._validate_metadata()

    def _validate_metadata(self) -> None:
        if self.metadata.get("node_feature_names") is not None:
            names = self.metadata["node_feature_names"]
            if not isinstance(names, (list, tuple)) or any(
                not isinstance(name, str) or not name.strip() for name in names
            ):
                raise TypeError(
                    "metadata.node_feature_names must be a sequence of non-empty strings."
                )
            if len(set(names)) != len(names):
                raise ValueError("metadata.node_feature_names must be unique.")
            if len(names) != self.graph.node_features.shape[-1]:
                raise ValueError(
                    "metadata.node_feature_names length must match node feature dimension."
                )

        if self.metadata.get("keypoint_order") is not None:
            validate_keypoint_order(
                self.metadata["keypoint_order"],
                num_nodes=self.graph.node_features.shape[-2],
            )

        graph_names = getattr(self.graph, "feature_names", None)
        metadata_names = self.metadata.get("node_feature_names")
        if graph_names is not None and metadata_names is not None:
            if tuple(graph_names) != tuple(metadata_names):
                raise ValueError(
                    "metadata.node_feature_names must match graph.feature_names."
                )

        graph_order = getattr(self.graph, "keypoint_types", None)
        metadata_order = self.metadata.get("keypoint_order")
        if graph_order is not None and metadata_order is not None:
            normalized_graph_order = tuple(
                item.value if hasattr(item, "value") else item
                for item in graph_order
            )
            if normalized_graph_order != tuple(metadata_order):
                raise ValueError(
                    "metadata.keypoint_order must match graph.keypoint_types."
                )

        if "video_id" in self.metadata:
            try:
                normalize_video_id(self.metadata["video_id"])
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "metadata.video_id must be a valid string or integer identifier."
                ) from exc

        if "track_id" in self.metadata:
            track_id = self.metadata["track_id"]
            if not isinstance(track_id, str) or not track_id:
                raise ValueError("metadata.track_id must be a canonical non-empty string.")
            if normalize_track_id(track_id) != track_id:
                raise ValueError("metadata.track_id is not in canonical form.")

        if "start_frame" in self.metadata:
            start_frame = self.metadata["start_frame"]

            if isinstance(start_frame, bool) or not isinstance(
                start_frame,
                (int, np.integer),
            ):
                raise TypeError(
                    "metadata.start_frame must be an integer frame index, not a boolean."
                )

            if start_frame < 0:
                raise ValueError(
                    "metadata.start_frame cannot be negative."
                )

        if "end_frame" in self.metadata:
            end_frame = self.metadata["end_frame"]

            if isinstance(end_frame, bool) or not isinstance(
                end_frame,
                (int, np.integer),
            ):
                raise TypeError(
                    "metadata.end_frame must be an integer frame index, not a boolean."
                )

            if end_frame < 0:
                raise ValueError(
                    "metadata.end_frame cannot be negative."
                )

        if (
            self.metadata is not None
            and "start_frame" in self.metadata
            and "end_frame" in self.metadata
        ):
            if (
                self.metadata["end_frame"]
                < self.metadata["start_frame"]
            ):
                raise ValueError(
                    "metadata.end_frame must be greater "
                    "than or equal to metadata.start_frame."
                )

    def get_metadata(
        self,
        key: str,
        default: Any = None,
    ) -> Any:
        if self.metadata is None:
            return default

        return self.metadata.get(key, default)
