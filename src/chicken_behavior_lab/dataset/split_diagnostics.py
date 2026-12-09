
from __future__ import annotations

from collections import Counter
from numbers import Integral
from dataclasses import dataclass
from typing import Any, Sequence

from chicken_behavior_lab.dataset.sample import GraphSample
from chicken_behavior_lab.core.identifiers import normalize_track_id, normalize_video_id


@dataclass(slots=True)
class SplitDiagnosticsReport:
    """Serializable diagnostics for a group-aware dataset split."""

    group_key: str
    sample_counts: dict[str, int]
    sample_ratios: dict[str, float]
    group_counts: dict[str, int]
    class_counts: dict[str, dict[str, int]]
    class_group_counts: dict[str, int]
    class_split_coverage: dict[str, dict[str, bool]]
    group_overlaps: dict[str, list[str]]
    video_overlaps: dict[str, list[str]]
    duplicate_sample_ids: list[str]
    duplicate_source_intervals: list[str]
    overlapping_source_intervals: list[str]
    train_classes: list[str]
    validation_only_classes: list[str]
    test_only_classes: list[str]

    @property
    def has_group_leakage(self) -> bool:
        """Return whether any grouping identity appears in multiple splits."""
        return any(bool(groups) for groups in self.group_overlaps.values())

    @property
    def has_video_leakage(self) -> bool:
        """Return whether a source video appears in multiple splits."""
        return any(bool(videos) for videos in self.video_overlaps.values())

    @property
    def has_unknown_classes(self) -> bool:
        """Return whether validation or test contains classes absent from train."""
        return bool(self.validation_only_classes or self.test_only_classes)

    @property
    def is_valid(self) -> bool:
        """Return whether core split-integrity checks pass."""
        return (
            not self.has_group_leakage
            and not self.duplicate_sample_ids
            and not self.duplicate_source_intervals
            and not self.has_unknown_classes
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert the report to JSON-compatible Python values."""
        return {
            "is_valid": self.is_valid,
            "group_key": self.group_key,
            "has_group_leakage": self.has_group_leakage,
            "has_unknown_classes": self.has_unknown_classes,
            "sample_counts": dict(self.sample_counts),
            "sample_ratios": dict(self.sample_ratios),
            "group_counts": dict(self.group_counts),
            "class_counts": {
                split: dict(sorted(counts.items()))
                for split, counts in self.class_counts.items()
            },
            "class_group_counts": dict(sorted(self.class_group_counts.items())),
            "class_split_coverage": {
                label: dict(coverage)
                for label, coverage in sorted(self.class_split_coverage.items())
            },
            "group_overlaps": {
                name: list(groups)
                for name, groups in self.group_overlaps.items()
            },
            "has_video_leakage": self.has_video_leakage,
            "video_overlaps": {
                name: list(videos)
                for name, videos in self.video_overlaps.items()
            },
            "duplicate_sample_ids": list(self.duplicate_sample_ids),
            "duplicate_source_intervals": list(self.duplicate_source_intervals),
            "overlapping_source_intervals": list(self.overlapping_source_intervals),
            "train_classes": list(self.train_classes),
            "validation_only_classes": list(self.validation_only_classes),
            "test_only_classes": list(self.test_only_classes),
        }


def _group_id(sample: GraphSample, group_key: str) -> str:
    """Extract the group identity used to detect cross-split leakage."""
    metadata = sample.metadata or {}

    if group_key == "video_id":
        video_id = metadata.get("video_id")
        if video_id is None or not str(video_id).strip():
            raise ValueError(
                f"Sample {sample.sample_id!r} has no valid video_id."
            )
        return normalize_video_id(video_id)

    if group_key == "track_id":
        track_id = metadata.get("track_id")
        if track_id is None or not str(track_id).strip():
            raise ValueError(
                f"Sample {sample.sample_id!r} has no valid track_id."
            )

        # Track identifiers may repeat across videos, so include video_id.
        video_id = metadata.get("video_id")
        if video_id is None or not str(video_id).strip():
            raise ValueError(
                f"Sample {sample.sample_id!r} has no valid video_id "
                "required for track-level split diagnostics."
            )
        canonical_video_id = normalize_video_id(video_id)
        canonical_track_id = normalize_track_id(track_id)
        return f"{canonical_video_id}::track::{canonical_track_id}"

    raise ValueError("group_key must be either 'video_id' or 'track_id'.")


def _validate_samples(
    samples: Sequence[GraphSample],
    split_name: str,
) -> None:
    """Validate basic sample integrity before computing diagnostics."""
    if not samples:
        raise ValueError(f"{split_name} split is empty.")

    for sample in samples:
        if not isinstance(sample.sample_id, str) or not sample.sample_id.strip():
            raise ValueError(
                f"{split_name} contains a sample with an invalid sample_id."
            )
        if not isinstance(sample.behavior_id, str) or not sample.behavior_id.strip():
            raise ValueError(
                f"{split_name} contains a sample with an invalid behavior_id."
            )


def inspect_split_quality(
    train_samples: Sequence[GraphSample],
    validation_samples: Sequence[GraphSample],
    test_samples: Sequence[GraphSample],
    *,
    group_key: str = "video_id",
) -> SplitDiagnosticsReport:
    """Inspect group isolation, class coverage, and split-size distributions.

    This function does not modify samples or rebalance the splits.
    Split samples before generating overlapping temporal windows.
    """
    splits = {
        "train": list(train_samples),
        "validation": list(validation_samples),
        "test": list(test_samples),
    }

    for split_name, samples in splits.items():
        _validate_samples(samples, split_name)

    groups = {
        split_name: {
            _group_id(sample, group_key)
            for sample in samples
        }
        for split_name, samples in splits.items()
    }

    group_overlaps = {
        "train_validation": sorted(groups["train"] & groups["validation"]),
        "train_test": sorted(groups["train"] & groups["test"]),
        "validation_test": sorted(groups["validation"] & groups["test"]),
    }

    # Always report source-video overlap, even when the selected split unit is
    # track_id. Track-disjoint samples can still share recording conditions.
    video_groups = {
        split_name: {
            normalize_video_id((sample.metadata or {}).get("video_id"))
            for sample in samples
        }
        for split_name, samples in splits.items()
    }
    video_overlaps = {
        "train_validation": sorted(video_groups["train"] & video_groups["validation"]),
        "train_test": sorted(video_groups["train"] & video_groups["test"]),
        "validation_test": sorted(video_groups["validation"] & video_groups["test"]),
    }

    sample_id_counts: Counter[str] = Counter(
        sample.sample_id
        for samples in splits.values()
        for sample in samples
    )
    duplicate_sample_ids = sorted(
        sample_id
        for sample_id, count in sample_id_counts.items()
        if count > 1
    )

    # Distinct sample IDs must not disguise the same source interval.
    # This is exact-interval detection; partial overlaps remain separate.
    source_interval_counts: Counter[tuple[str, str, int, int]] = Counter()
    for samples in splits.values():
        for sample in samples:
            metadata = sample.metadata or {}
            video_id = metadata.get("video_id")
            track_id = metadata.get("track_id")
            start_frame = metadata.get("start_frame")
            end_frame = metadata.get("end_frame")
            if (
                video_id is None
                or track_id is None
                or isinstance(start_frame, bool)
                or not isinstance(start_frame, Integral)
                or isinstance(end_frame, bool)
                or not isinstance(end_frame, Integral)
                or start_frame < 0
                or end_frame < start_frame
            ):
                continue
            key = (
                normalize_video_id(video_id),
                normalize_track_id(track_id),
                int(start_frame),
                int(end_frame),
            )
            source_interval_counts[key] += 1

    duplicate_source_intervals = sorted(
        f"{video_id}::{track_id}::frames::{start_frame}-{end_frame}"
        for (video_id, track_id, start_frame, end_frame), count
        in source_interval_counts.items()
        if count > 1
    )

    # Report partial temporal overlap between distinct samples from the same
    # source track. This is diagnostic only: overlapping annotations can be
    # legitimate, so they are not automatically treated as split leakage.
    intervals_by_source: dict[tuple[str, str], list[tuple[int, int, str, str]]] = {}
    for split_name, samples in splits.items():
        for sample in samples:
            metadata = sample.metadata or {}
            video_id = metadata.get("video_id")
            track_id = metadata.get("track_id")
            start_frame = metadata.get("start_frame")
            end_frame = metadata.get("end_frame")
            if (
                video_id is None
                or track_id is None
                or isinstance(start_frame, bool)
                or not isinstance(start_frame, Integral)
                or isinstance(end_frame, bool)
                or not isinstance(end_frame, Integral)
                or start_frame < 0
                or end_frame < start_frame
            ):
                continue
            source_key = (
                normalize_video_id(video_id),
                normalize_track_id(track_id),
            )
            intervals_by_source.setdefault(source_key, []).append(
                (int(start_frame), int(end_frame), split_name, sample.sample_id)
            )

    overlapping_source_intervals: list[str] = []
    for (video_id, track_id), intervals in sorted(intervals_by_source.items()):
        ordered = sorted(intervals, key=lambda item: (item[0], item[1], item[2], item[3]))
        active: list[tuple[int, int, str, str]] = []
        for current in ordered:
            start_frame, end_frame, split_name, sample_id = current
            active = [item for item in active if item[1] >= start_frame]
            for other in active:
                other_start, other_end, other_split, other_id = other
                if other_start == start_frame and other_end == end_frame:
                    continue
                overlap_start = max(start_frame, other_start)
                overlap_end = min(end_frame, other_end)
                overlapping_source_intervals.append(
                    f"{video_id}::{track_id}::{other_split}:{other_id}"
                    f"[{other_start}-{other_end}] <-> "
                    f"{split_name}:{sample_id}[{start_frame}-{end_frame}] "
                    f"overlap={overlap_start}-{overlap_end}"
                )
            active.append(current)

    overlapping_source_intervals.sort()

    sample_counts = {
        split_name: len(samples)
        for split_name, samples in splits.items()
    }
    total_samples = sum(sample_counts.values())

    sample_ratios = {
        split_name: count / total_samples
        for split_name, count in sample_counts.items()
    }

    class_counts = {
        split_name: dict(Counter(
            sample.behavior_id for sample in samples
        ))
        for split_name, samples in splits.items()
    }
    class_groups: dict[str, set[str]] = {}
    class_split_coverage: dict[str, dict[str, bool]] = {}
    for split_name, samples in splits.items():
        for sample in samples:
            label = sample.behavior_id
            class_groups.setdefault(label, set()).add(
                _group_id(sample, group_key)
            )
    for label in sorted(class_groups):
        class_split_coverage[label] = {
            split_name: class_counts[split_name].get(label, 0) > 0
            for split_name in splits
        }

    train_classes = set(class_counts["train"])
    validation_classes = set(class_counts["validation"])
    test_classes = set(class_counts["test"])

    return SplitDiagnosticsReport(
        group_key=group_key,
        sample_counts=sample_counts,
        sample_ratios=sample_ratios,
        group_counts={
            split_name: len(split_groups)
            for split_name, split_groups in groups.items()
        },
        class_counts=class_counts,
        class_group_counts={
            label: len(group_ids) for label, group_ids in class_groups.items()
        },
        class_split_coverage=class_split_coverage,
        group_overlaps=group_overlaps,
        video_overlaps=video_overlaps,
        duplicate_sample_ids=duplicate_sample_ids,
        duplicate_source_intervals=duplicate_source_intervals,
        overlapping_source_intervals=overlapping_source_intervals,
        train_classes=sorted(train_classes),
        validation_only_classes=sorted(validation_classes - train_classes),
        test_only_classes=sorted(test_classes - train_classes),
    )
