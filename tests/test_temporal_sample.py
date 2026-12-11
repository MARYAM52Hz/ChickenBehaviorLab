from __future__ import annotations

import numpy as np
import pytest

from chicken_behavior_lab.dataset.sample import (
    GraphSample,
)

from chicken_behavior_lab.dataset.temporal_sample import (
    TemporalGraphSample,
)


class DummyGraph:
    def __init__(self) -> None:
        self.node_features = np.zeros(
            (3, 4),
            dtype=np.float32,
        )

        self.edge_index = np.array(
            [
                [0, 1],
                [1, 2],
            ],
            dtype=np.int64,
        )

        self.edge_features = None

    def validate(self) -> None:
        pass


def make_graph_sample(
    frame: int,
    *,
    video_id: str = "video_001",
    track_id: int = 1,
    label: int = 0,
    behavior_id: str = "feeding",
) -> GraphSample:

    return GraphSample(
        graph=DummyGraph(),
        label=label,
        behavior_id=behavior_id,
        sample_id=f"sample_{frame}",
        metadata={
            "video_id": video_id,
            "track_id": track_id,
            "start_frame": frame,
            "end_frame": frame,
        },
    )


def test_graph_sample_rejects_boolean_labels() -> None:
    sample = make_graph_sample(10, label=True)

    with pytest.raises(TypeError, match="label"):
        sample.validate()


@pytest.mark.parametrize("frame_field", ["start_frame", "end_frame"])
def test_graph_sample_rejects_boolean_frame_indices(frame_field: str) -> None:
    sample = make_graph_sample(10)
    sample.metadata[frame_field] = True

    with pytest.raises(TypeError, match=frame_field):
        sample.validate()


@pytest.mark.parametrize(
    "metadata, error_type, message",
    [
        ({"keypoint_order": ["beak", "head", "unknown"]}, ValueError, "canonical keypoint"),
        ({"keypoint_order": ["beak", "head"]}, ValueError, "length"),
        ({"node_feature_names": ["x", "y"]}, ValueError, "feature dimension"),
        ({"node_feature_names": ["x", "x", "z", "w"]}, ValueError, "unique"),
        ({"node_feature_names": ["x", 1, "z", "w"]}, TypeError, "non-empty strings"),
    ],
)
def test_graph_sample_validates_direct_feature_schema_metadata(metadata, error_type, message):
    sample = make_graph_sample(0)
    sample.metadata.update(metadata)
    with pytest.raises(error_type, match=message):
        sample.validate()


def test_temporal_sample_rejects_keypoint_order_change_between_frames():
    first = make_graph_sample(0)
    second = make_graph_sample(1)
    first.metadata["keypoint_order"] = ("beak", "head", "neck")
    second.metadata["keypoint_order"] = ("head", "beak", "neck")
    sample = TemporalGraphSample(
        graphs=[first, second],
        label=0,
        behavior_id="feeding",
        sample_id="keypoint-order-mismatch",
    )
    with pytest.raises(ValueError, match="same keypoint_order"):
        sample.validate()


def test_temporal_sample_rejects_feature_schema_presence_mismatch():
    first = make_graph_sample(0)
    second = make_graph_sample(1)
    first.metadata["node_feature_names"] = ("x", "y", "z", "confidence")
    sample = TemporalGraphSample(
        graphs=[first, second],
        label=0,
        behavior_id="feeding",
        sample_id="feature-schema-mismatch",
    )
    with pytest.raises(ValueError, match="consistently declare node_feature_names"):
        sample.validate()


def test_temporal_graph_sample() -> None:
    graphs = [
        make_graph_sample(0),
        make_graph_sample(1),
        make_graph_sample(2),
    ]

    sample = TemporalGraphSample(
        graphs=graphs,
        label=0,
        behavior_id="feeding",
        sample_id="temporal_001",
    )

    sample.validate()

    assert len(sample) == 3
    assert sample.sequence_length == 3
    assert sample.video_id == "video_001"
    assert sample.track_id == "track_1"
    assert sample.first_frame == 0
    assert sample.last_frame == 2


def test_temporal_sample_rejects_empty_graphs() -> None:
    sample = TemporalGraphSample(
        graphs=[],
        label=0,
        behavior_id="feeding",
        sample_id="empty",
    )

    with pytest.raises(ValueError):
        sample.validate()


def test_temporal_sample_rejects_video_mismatch() -> None:
    sample = TemporalGraphSample(
        graphs=[
            make_graph_sample(
                0,
                video_id="video_001",
            ),
            make_graph_sample(
                1,
                video_id="video_002",
            ),
        ],
        label=0,
        behavior_id="feeding",
        sample_id="mismatch",
    )

    with pytest.raises(ValueError):
        sample.validate()


def test_temporal_sample_rejects_outer_video_id_mismatch() -> None:
    sample = TemporalGraphSample(
        graphs=[make_graph_sample(0, video_id="video_001")],
        label=0,
        behavior_id="feeding",
        sample_id="outer-video-mismatch",
        metadata={"video_id": "video_002"},
    )

    with pytest.raises(ValueError, match="metadata.video_id"):
        sample.validate()


def test_temporal_sample_rejects_outer_track_id_mismatch() -> None:
    sample = TemporalGraphSample(
        graphs=[make_graph_sample(0, track_id=1)],
        label=0,
        behavior_id="feeding",
        sample_id="outer-track-mismatch",
        metadata={"track_id": "track_2"},
    )

    with pytest.raises(ValueError, match="metadata.track_id"):
        sample.validate()


def test_temporal_sample_rejects_missing_identity_disagreement() -> None:
    first = make_graph_sample(0, video_id="video_001")
    second = make_graph_sample(1, video_id="video_002")
    sample = TemporalGraphSample(
        graphs=[first, second],
        label=0,
        behavior_id="feeding",
        sample_id="graph-video-mismatch",
    )

    with pytest.raises(ValueError, match="same video_id"):
        sample.validate()


def test_temporal_sample_accepts_canonical_equivalent_video_ids() -> None:
    first = make_graph_sample(0, video_id=" video_001 ")
    second = make_graph_sample(1, video_id="video_001")
    sample = TemporalGraphSample(
        graphs=[first, second],
        label=0,
        behavior_id="feeding",
        sample_id="canonical-video",
        metadata={"video_id": "video_001"},
    )

    sample.validate()
    assert sample.video_id == "video_001"


@pytest.mark.parametrize("video_id", [True, "", "   ", None, object()])
def test_graph_sample_rejects_invalid_video_identifiers(video_id) -> None:
    sample = make_graph_sample(10)
    sample.metadata["video_id"] = video_id

    with pytest.raises(ValueError, match="metadata.video_id"):
        sample.validate()


@pytest.mark.parametrize("field,value", [
    ("sample_id", 7),
    ("sample_id", ""),
    ("behavior_id", False),
    ("behavior_id", ""),
])
def test_graph_sample_rejects_invalid_string_identifiers(field, value) -> None:
    sample = make_graph_sample(10)
    setattr(sample, field, value)

    expected_error = ValueError if isinstance(value, str) and not value.strip() else TypeError
    with pytest.raises(expected_error, match=field):
        sample.validate()
