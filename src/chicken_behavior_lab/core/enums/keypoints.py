"""
ChickenBehaviorLab Keypoint Types
==================================
"""

from __future__ import annotations

from enum import Enum


class KeypointType(str, Enum):
    """
    Canonical anatomical keypoints defined by CBAS.
    """

    BEAK = "beak"

    HEAD = "head"

    NECK = "neck"

    BODY_CENTER = "body_center"

    LEFT_WING = "left_wing"

    RIGHT_WING = "right_wing"

    TAIL = "tail"

    LEFT_HIP = "left_hip"

    RIGHT_HIP = "right_hip"

    LEFT_KNEE = "left_knee"

    RIGHT_KNEE = "right_knee"

    LEFT_FOOT = "left_foot"

    RIGHT_FOOT = "right_foot"


def validate_keypoint_order(value, *, num_nodes: int) -> tuple[str, ...] | None:
    """Validate an optional ordered list of canonical anatomical keypoint names."""
    if value is None:
        return None
    if not isinstance(value, (list, tuple)):
        raise TypeError("keypoint_order must be a sequence of canonical keypoint names.")
    if any(not isinstance(item, str) or not item.strip() for item in value):
        raise TypeError("keypoint_order must contain only non-empty strings.")
    try:
        canonical = tuple(KeypointType(item).value for item in value)
    except ValueError as exc:
        raise ValueError("keypoint_order contains an unknown canonical keypoint name.") from exc
    if len(canonical) != num_nodes:
        raise ValueError("keypoint_order length must match the number of graph nodes.")
    if len(set(canonical)) != len(canonical):
        raise ValueError("keypoint_order must identify each graph node exactly once.")
    return canonical
