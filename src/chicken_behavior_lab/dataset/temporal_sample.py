from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from chicken_behavior_lab.dataset.sample import GraphSample
from chicken_behavior_lab.core.identifiers import normalize_track_id, normalize_video_id


@dataclass(slots=True)
class TemporalGraphSample:
    """
    A temporal sequence of graph samples representing one behavior window.

    Each element in `graphs` corresponds to one temporal step.

    Expected structure:

        graphs[0] -> frame/window t
        graphs[1] -> frame/window t+1
        ...
        graphs[T-1] -> frame/window t+T-1
    """

    graphs: list[GraphSample]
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
        if not self.graphs:
            raise ValueError(
                "TemporalGraphSample must contain at least one graph."
            )

        if not isinstance(self.label, int):
            raise TypeError(
                "label must be an integer."
            )

        if self.label < 0:
            raise ValueError(
                "label cannot be negative."
            )

        if not self.behavior_id:
            raise ValueError(
                "behavior_id cannot be empty."
            )

        if not self.sample_id:
            raise ValueError(
                "sample_id cannot be empty."
            )

        for index, graph_sample in enumerate(self.graphs):
            if not isinstance(
                graph_sample,
                GraphSample,
            ):
                raise TypeError(
                    "Every temporal element must be a GraphSample. "
                    f"Invalid element at index {index}."
                )

            graph_sample.validate()

        self._validate_graph_consistency()
        self._validate_metadata()

    def _validate_graph_consistency(self) -> None:
        """Ensure all available graph identities agree with the temporal sample."""
        graph_video_ids: set[str] = set()
        graph_track_ids: set[str] = set()

        for index, graph_sample in enumerate(self.graphs):
            raw_video_id = graph_sample.get_metadata("video_id")
            raw_track_id = graph_sample.get_metadata("track_id")

            if raw_video_id is not None:
                try:
                    graph_video_ids.add(normalize_video_id(raw_video_id))
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        "Temporal graph contains an invalid video_id "
                        f"at index {index}."
                    ) from exc

            if raw_track_id is not None:
                try:
                    graph_track_ids.add(normalize_track_id(raw_track_id))
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        "Temporal graph contains an invalid track_id "
                        f"at index {index}."
                    ) from exc

        if len(graph_video_ids) > 1:
            raise ValueError(
                "All graphs in a temporal sample must belong to the same video_id."
            )
        if len(graph_track_ids) > 1:
            raise ValueError(
                "All graphs in a temporal sample must belong to the same track_id."
            )

        def declared_schema(graph_sample: GraphSample, field: str):
            metadata = graph_sample.metadata or {}
            value = metadata.get(field)
            if value is not None:
                return tuple(value)
            graph = graph_sample.graph
            if field == "keypoint_order":
                value = getattr(graph, "keypoint_types", None)
                if value is not None:
                    return tuple(
                        item.value if hasattr(item, "value") else item
                        for item in value
                    )
            elif field == "node_feature_names":
                value = getattr(graph, "feature_names", None)
                if value is not None:
                    return tuple(value)
            return None

        schema_fields = ("keypoint_order", "node_feature_names")
        reference_sample = self.graphs[0]
        for field in schema_fields:
            reference_value = declared_schema(reference_sample, field)
            for index, graph_sample in enumerate(self.graphs[1:], start=1):
                current_value = declared_schema(graph_sample, field)
                if (current_value is None) != (reference_value is None):
                    raise ValueError(
                        f"All graphs in a temporal sample must consistently declare {field}."
                    )
                if current_value is not None and current_value != reference_value:
                    raise ValueError(
                        f"All graphs in a temporal sample must use the same {field} and order "
                        f"(frame {index})."
                    )

        if self.metadata is None:
            return

        sample_video_id = self.metadata.get("video_id")
        if sample_video_id is not None:
            try:
                sample_video_id = normalize_video_id(sample_video_id)
            except (TypeError, ValueError) as exc:
                raise ValueError("Temporal sample has an invalid metadata.video_id.") from exc
            if graph_video_ids and sample_video_id not in graph_video_ids:
                raise ValueError(
                    "Temporal sample metadata.video_id does not match its graph samples."
                )

        sample_track_id = self.metadata.get("track_id")
        if sample_track_id is not None:
            try:
                sample_track_id = normalize_track_id(sample_track_id)
            except (TypeError, ValueError) as exc:
                raise ValueError("Temporal sample has an invalid metadata.track_id.") from exc
            if graph_track_ids and sample_track_id not in graph_track_ids:
                raise ValueError(
                    "Temporal sample metadata.track_id does not match its graph samples."
                )

    def _validate_metadata(self) -> None:
        if self.metadata is None:
            return

        if not isinstance(
            self.metadata,
            dict,
        ):
            raise TypeError(
                "metadata must be a dictionary or None."
            )

        if "video_id" in self.metadata:
            if not self.metadata["video_id"]:
                raise ValueError(
                    "metadata.video_id cannot be empty."
                )

        if "track_id" in self.metadata:
            track_id = self.metadata["track_id"]
            if not isinstance(track_id, str) or not track_id:
                raise ValueError("metadata.track_id must be a canonical non-empty string.")
            if normalize_track_id(track_id) != track_id:
                raise ValueError("metadata.track_id is not in canonical form.")

        if "start_frame" in self.metadata:
            start_frame = self.metadata[
                "start_frame"
            ]

            if not isinstance(
                start_frame,
                int,
            ):
                raise TypeError(
                    "metadata.start_frame must be an integer."
                )

            if start_frame < 0:
                raise ValueError(
                    "metadata.start_frame cannot be negative."
                )

        if "end_frame" in self.metadata:
            end_frame = self.metadata[
                "end_frame"
            ]

            if not isinstance(
                end_frame,
                int,
            ):
                raise TypeError(
                    "metadata.end_frame must be an integer."
                )

            if end_frame < 0:
                raise ValueError(
                    "metadata.end_frame cannot be negative."
                )

        if (
            "start_frame" in self.metadata
            and "end_frame" in self.metadata
        ):
            if (
                self.metadata["end_frame"]
                < self.metadata["start_frame"]
            ):
                raise ValueError(
                    "metadata.end_frame must be greater than "
                    "or equal to metadata.start_frame."
                )

    def __len__(self) -> int:
        return len(self.graphs)

    @property
    def video_id(self) -> str | None:
        if self.metadata is not None:
            value = self.metadata.get(
                "video_id"
            )

            if value is not None:
                return str(value)

        value = self.graphs[0].get_metadata(
            "video_id"
        )

        if value is None:
            return None

        return str(value)

    @property
    def track_id(self) -> str | None:
        if self.metadata is not None:
            value = self.metadata.get(
                "track_id"
            )

            if value is not None:
                return normalize_track_id(value)

        value = self.graphs[0].get_metadata(
            "track_id"
        )

        if value is None:
            return None

        return normalize_track_id(value)

    @property
    def first_frame(self) -> int:
        if self.metadata is not None:
            value = self.metadata.get(
                "start_frame"
            )

            if value is not None:
                return int(value)

        value = self.graphs[0].get_metadata(
            "start_frame"
        )

        if value is None:
            return 0

        return int(value)

    @property
    def last_frame(self) -> int:
        if self.metadata is not None:
            value = self.metadata.get(
                "end_frame"
            )

            if value is not None:
                return int(value)

        value = self.graphs[-1].get_metadata(
            "end_frame"
        )

        if value is None:
            return self.first_frame

        return int(value)

    @property
    def sequence_length(self) -> int:
        return len(self.graphs)

    @property
    def samples(self) -> list[GraphSample]:
        """Backward-compatible alias for the graph samples in this window."""
        return self.graphs

    @property
    def start_frame(self) -> int:
        return self.first_frame

    @property
    def end_frame(self) -> int:
        return self.last_frame

    def get_metadata(
        self,
        key: str,
        default: Any = None,
    ) -> Any:
        if self.metadata is None:
            return default

        return self.metadata.get(
            key,
            default,
        )
