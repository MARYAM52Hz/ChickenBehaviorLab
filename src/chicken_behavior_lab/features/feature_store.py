"""Persist temporal skeleton features as compressed NumPy archives."""

from __future__ import annotations

from pathlib import Path
import re

import numpy as np

from chicken_behavior_lab.features.temporal_features import TemporalFeatureSequence
from chicken_behavior_lab.core.enums.keypoints import (
    KeypointType,
    validate_keypoint_order,
)
from chicken_behavior_lab.core.identifiers import normalize_track_id
from chicken_behavior_lab.features.edge_contract import (
    validate_binary_mask,
    validate_node_feature_array,
)


_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


class FeatureStore:
    """Store one temporal feature sequence per video and tracked individual."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _validate_identifier(value: str, name: str) -> str:
        if not isinstance(value, str) or not _SAFE_ID.fullmatch(value) or value in {".", ".."}:
            raise ValueError(f"{name} must be a safe non-empty identifier.")
        return value

    @staticmethod
    def _normalize_track_id(track_id: str | int) -> str:
        return normalize_track_id(track_id)

    def _get_path(self, video_id: str, track_id: str | int) -> Path:
        safe_video_id = self._validate_identifier(video_id, "video_id")
        safe_track_id = self._normalize_track_id(track_id)
        return self.root / safe_video_id / f"{safe_track_id}.npz"

    @staticmethod
    def _validate_sequence(sequence: TemporalFeatureSequence) -> None:
        if not isinstance(sequence, TemporalFeatureSequence):
            raise TypeError("sequence must be a TemporalFeatureSequence.")
        features = validate_node_feature_array(sequence.features)
        temporal_length, num_keypoints, _ = features.shape
        frame_mask = validate_binary_mask(
            sequence.frame_mask, name="frame_mask", shape=(temporal_length,)
        )
        validate_binary_mask(
            sequence.keypoint_mask,
            name="keypoint_mask",
            shape=(temporal_length, num_keypoints),
        )
        if len(sequence.frame_ids) != temporal_length:
            raise ValueError("frame_ids length must match the temporal dimension.")
        if any(not isinstance(frame_id, str) for frame_id in sequence.frame_ids):
            raise TypeError("frame_ids must contain only strings.")
        if any(
            frame_mask[index] and not frame_id.strip()
            for index, frame_id in enumerate(sequence.frame_ids)
        ):
            raise ValueError("Valid frames must have non-empty frame_ids.")
        if sequence.feature_names is not None:
            if (
                not isinstance(sequence.feature_names, (list, tuple))
                or any(not isinstance(name, str) or not name.strip()
                       for name in sequence.feature_names)
            ):
                raise TypeError("feature_names must contain only non-empty strings.")
            if len(sequence.feature_names) != sequence.features.shape[2]:
                raise ValueError("feature_names length must match the feature dimension.")
            if len(set(sequence.feature_names)) != len(sequence.feature_names):
                raise ValueError("feature_names must be unique.")
        if sequence.keypoint_types is not None:
            if any(not isinstance(item, KeypointType) for item in sequence.keypoint_types):
                raise TypeError("keypoint_types must contain only canonical KeypointType values.")
            validate_keypoint_order(
                tuple(item.value for item in sequence.keypoint_types),
                num_nodes=num_keypoints,
            )

    def save(
        self,
        video_id: str,
        track_id: str | int,
        sequence: TemporalFeatureSequence,
    ) -> Path:
        self._validate_sequence(sequence)
        path = self._get_path(video_id, track_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            features=sequence.features,
            frame_mask=sequence.frame_mask,
            keypoint_mask=sequence.keypoint_mask,
            frame_ids=np.asarray(sequence.frame_ids, dtype=str),
            feature_names=np.asarray(sequence.feature_names or (), dtype=str),
            keypoint_types=np.asarray(
                [item.value for item in sequence.keypoint_types]
                if sequence.keypoint_types is not None else (),
                dtype=str,
            ),
        )
        return path

    def load(
        self,
        video_id: str,
        track_id: str | int,
        start_frame: str | int | None = None,
        end_frame: str | int | None = None,
    ) -> TemporalFeatureSequence:
        path = self._get_path(video_id, track_id)
        if not path.exists():
            raise FileNotFoundError(f"Feature sequence not found: {path}")

        with np.load(path, allow_pickle=False) as data:
            def read_string_sequence(field: str) -> tuple[str, ...] | None:
                if field not in data:
                    return None
                values = data[field].tolist()
                if not isinstance(values, list) or any(
                    not isinstance(item, str) for item in values
                ):
                    raise TypeError(f"{field} must contain only strings.")
                return tuple(values)

            frame_ids = read_string_sequence("frame_ids")
            if frame_ids is None:
                raise ValueError("Feature archive is missing frame_ids.")
            feature_names = read_string_sequence("feature_names")
            keypoint_names = read_string_sequence("keypoint_types")
            sequence = TemporalFeatureSequence(
                features=data["features"],
                frame_mask=data["frame_mask"],
                keypoint_mask=data["keypoint_mask"],
                frame_ids=frame_ids,
                feature_names=feature_names or None,
                keypoint_types=(
                    tuple(KeypointType(item) for item in keypoint_names)
                    if keypoint_names else None
                ),
            )
        self._validate_sequence(sequence)

        if start_frame is None and end_frame is None:
            return sequence
        return self._slice_sequence(sequence, start_frame, end_frame)

    @staticmethod
    def _slice_sequence(
        sequence: TemporalFeatureSequence,
        start_frame: str | int | None,
        end_frame: str | int | None,
    ) -> TemporalFeatureSequence:
        if start_frame is None or end_frame is None:
            raise ValueError("Both start_frame and end_frame must be provided for slicing.")

        frame_ids = list(sequence.frame_ids)
        try:
            first_index = frame_ids.index(str(start_frame))
            last_index = frame_ids.index(str(end_frame))
        except ValueError as exc:
            raise ValueError("Requested frame range is not available in the feature sequence.") from exc
        if first_index > last_index:
            raise ValueError("Invalid frame ordering.")

        return TemporalFeatureSequence(
            features=sequence.features[first_index:last_index + 1],
            frame_mask=sequence.frame_mask[first_index:last_index + 1],
            keypoint_mask=sequence.keypoint_mask[first_index:last_index + 1],
            frame_ids=tuple(frame_ids[first_index:last_index + 1]),
            keypoint_types=sequence.keypoint_types,
            feature_names=sequence.feature_names,
        )

    def exists(self, video_id: str, track_id: str | int) -> bool:
        return self._get_path(video_id, track_id).exists()

    def delete(self, video_id: str, track_id: str | int) -> None:
        path = self._get_path(video_id, track_id)
        if path.exists():
            path.unlink()
