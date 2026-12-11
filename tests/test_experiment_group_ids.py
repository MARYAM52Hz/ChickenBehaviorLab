from __future__ import annotations

from types import SimpleNamespace

import pytest

from chicken_behavior_lab.experiments.temporal_experiment import _group_ids


@pytest.mark.parametrize(
    ("group_key", "metadata", "expected"),
    [
        ("video_id", {"video_id": " video_01 "}, ["video_01"]),
        (
            "track_id",
            {"video_id": " video_01 ", "track_id": 1},
            ["video_01::track::track_1"],
        ),
        (
            "track_id",
            {"video_id": "video_01", "track_id": "track_1"},
            ["video_01::track::track_1"],
        ),
    ],
)
def test_manifest_group_ids_use_canonical_split_identity(
    group_key: str,
    metadata: dict,
    expected: list[str],
) -> None:
    samples = [SimpleNamespace(sample_id="sample_1", metadata=metadata)]

    assert _group_ids(samples, group_key) == expected


@pytest.mark.parametrize(
    ("group_key", "metadata"),
    [
        ("video_id", {"video_id": "  "}),
        ("video_id", {"video_id": True}),
        ("track_id", {"video_id": "video_01"}),
        ("track_id", {"video_id": "video_01", "track_id": True}),
        ("track_id", {"video_id": None, "track_id": 1}),
    ],
)
def test_manifest_group_ids_reject_invalid_source_identifiers(
    group_key: str,
    metadata: dict,
) -> None:
    samples = [SimpleNamespace(sample_id="sample_1", metadata=metadata)]

    with pytest.raises(ValueError, match="valid"):
        _group_ids(samples, group_key)
