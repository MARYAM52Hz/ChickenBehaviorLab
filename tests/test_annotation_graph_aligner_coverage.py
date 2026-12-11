from __future__ import annotations

import pytest

from chicken_behavior_lab.alignment.annotation_graph_aligner import AnnotationGraphAligner
from chicken_behavior_lab.annotations.schema import AnnotationSet, BehaviorAnnotation
from chicken_behavior_lab.dataset.sample import GraphSample


class FakeGraph:
    def validate(self):
        pass


def make_sample(start_frame: int = 10, end_frame: int = 19) -> GraphSample:
    return GraphSample(
        graph=FakeGraph(),
        label=0,
        behavior_id="unassigned",
        sample_id="sample_001",
        metadata={
            "video_id": "video_001",
            "track_id": "track_1",
            "start_frame": start_frame,
            "end_frame": end_frame,
        },
    )


def annotation(
    start_frame: int,
    end_frame: int,
    behavior_id: str = "feeding",
    *,
    annotation_id: str | None = None,
    annotator_id: str | None = None,
    confidence: float | None = None,
    attributes: dict | None = None,
) -> BehaviorAnnotation:
    return BehaviorAnnotation(
        track_id=1,
        behavior_id=behavior_id,
        start_frame=start_frame,
        end_frame=end_frame,
        annotation_id=annotation_id,
        annotator_id=annotator_id,
        confidence=confidence,
        attributes=attributes or {},
    )


@pytest.mark.parametrize(
    ("annotations", "missing_region"),
    [
        ((annotation(11, 19),), "start"),
        ((annotation(10, 18),), "end"),
        ((annotation(10, 13), annotation(15, 19)), "middle"),
    ],
)
def test_require_full_coverage_keeps_partial_interval_unlabeled(annotations, missing_region):
    aligner = AnnotationGraphAligner(require_full_coverage=True)
    annotation_set = AnnotationSet(video_id="video_001", annotations=annotations)

    result = aligner.align([make_sample()], annotation_set)

    assert result.num_labeled == 0
    assert result.num_unlabeled == 1
    assert result.unlabeled_samples[0].metadata["alignment_status"] == "unlabeled"
    assert result.unlabeled_samples[0].metadata["alignment_reason"] == "partial_annotation_coverage"


def test_require_full_coverage_accepts_union_of_adjacent_intervals():
    aligner = AnnotationGraphAligner(require_full_coverage=True)
    annotation_set = AnnotationSet(
        video_id="video_001",
        annotations=(
            annotation(10, 14),
            annotation(15, 19),
        ),
    )

    result = aligner.align([make_sample()], annotation_set)

    assert result.num_labeled == 1
    assert result.labeled_samples[0].behavior_id == "feeding"


def test_partial_overlap_remains_allowed_when_full_coverage_is_disabled():
    aligner = AnnotationGraphAligner(require_full_coverage=False)
    annotation_set = AnnotationSet(
        video_id="video_001",
        annotations=(annotation(12, 15),),
    )

    result = aligner.align([make_sample()], annotation_set)

    assert result.num_labeled == 1


def test_no_matching_annotation_is_reported_as_unlabeled_even_with_full_coverage():
    aligner = AnnotationGraphAligner(require_full_coverage=True)
    annotation_set = AnnotationSet(video_id="video_001", annotations=())

    result = aligner.align([make_sample()], annotation_set)

    assert result.num_labeled == 0
    assert result.num_unlabeled == 1
    assert result.num_conflicts == 0
    assert result.unlabeled_samples[0].sample_id == "sample_001"


def test_multiple_same_behavior_intervals_can_cover_full_sample():
    aligner = AnnotationGraphAligner(require_full_coverage=True)
    annotation_set = AnnotationSet(
        video_id="video_001",
        annotations=(
            annotation(10, 12),
            annotation(13, 16),
            annotation(17, 19),
        ),
    )

    result = aligner.align([make_sample()], annotation_set)

    assert result.num_labeled == 1
    assert result.num_unlabeled == 0
    assert result.labeled_samples[0].behavior_id == "feeding"


def test_different_behaviors_within_sample_are_rejected_as_conflict():
    aligner = AnnotationGraphAligner(
        strict_conflicts=False,
        require_full_coverage=True,
    )
    annotation_set = AnnotationSet(
        video_id="video_001",
        annotations=(
            annotation(10, 14, "feeding"),
            annotation(15, 19, "drinking"),
        ),
    )

    result = aligner.align([make_sample()], annotation_set)

    assert result.num_labeled == 0
    assert result.num_unlabeled == 0
    assert result.num_conflicts == 1
    assert result.conflicts[0].behavior_ids == ("drinking", "feeding")



def test_partial_sample_does_not_abort_other_fully_covered_samples():
    aligner = AnnotationGraphAligner(require_full_coverage=True)
    complete = make_sample()
    complete.sample_id = "complete"
    partial = make_sample()
    partial.sample_id = "partial"
    partial.metadata["start_frame"] = 20
    partial.metadata["end_frame"] = 29
    annotation_set = AnnotationSet(
        video_id="video_001",
        annotations=(
            annotation(10, 19, annotation_id="complete-1"),
            annotation(20, 25, annotation_id="partial-1"),
        ),
    )

    result = aligner.align([complete, partial], annotation_set)

    assert [sample.sample_id for sample in result.labeled_samples] == ["complete"]
    assert [sample.sample_id for sample in result.unlabeled_samples] == ["partial"]
    assert result.unlabeled_samples[0].metadata["alignment_reason"] == "partial_annotation_coverage"


def test_joint_coverage_preserves_all_annotation_provenance():
    aligner = AnnotationGraphAligner(require_full_coverage=True)
    annotation_set = AnnotationSet(
        video_id="video_001",
        annotations=(
            annotation(10, 14, annotation_id="a1", annotator_id="annotator-a", confidence=0.8, attributes={"source": "left"}),
            annotation(15, 19, annotation_id="a2", annotator_id="annotator-b", confidence=0.9, attributes={"source": "right"}),
        ),
    )

    result = aligner.align([make_sample()], annotation_set)
    sample = result.labeled_samples[0]

    assert sample.metadata["annotation_ids"] == ["a1", "a2"]
    assert [item["annotator_id"] for item in sample.metadata["annotation_provenance"]] == [
        "annotator-a", "annotator-b"
    ]
    assert [item["confidence"] for item in sample.metadata["annotation_provenance"]] == [0.8, 0.9]
    assert sample.metadata["annotation_id"] is None
    assert sample.metadata["annotation_confidence"] is None



def test_multiple_videos_keep_identical_track_ids_isolated():
    aligner = AnnotationGraphAligner(require_full_coverage=True)
    first = make_sample()
    first.sample_id = "video-001-sample"
    second = make_sample()
    second.sample_id = "video-002-sample"
    second.metadata["video_id"] = "video_002"

    annotation_sets = (
        AnnotationSet(
            video_id="video_001",
            annotations=(annotation(10, 19, "feeding", annotation_id="v1-a1"),),
        ),
        AnnotationSet(
            video_id="video_002",
            annotations=(annotation(10, 19, "walking", annotation_id="v2-a1"),),
        ),
    )

    result = aligner.align([first, second], annotation_sets)

    assert result.num_labeled == 2
    labels_by_video = {
        sample.metadata["video_id"]: sample.behavior_id
        for sample in result.labeled_samples
    }
    assert labels_by_video == {
        "video_001": "feeding",
        "video_002": "walking",
    }


def test_duplicate_annotation_sets_for_same_video_are_rejected():
    aligner = AnnotationGraphAligner(require_full_coverage=True)
    annotation_sets = (
        AnnotationSet(video_id="video_001", annotations=(annotation(10, 19),)),
        AnnotationSet(video_id="video_001", annotations=(annotation(10, 19, "walking"),)),
    )

    with pytest.raises(ValueError, match="Only one AnnotationSet is allowed per video_id"):
        aligner.align([make_sample()], annotation_sets)
