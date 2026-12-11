import numpy as np

from chicken_behavior_lab.core.enums.keypoints import KeypointType

from chicken_behavior_lab.features import (
    FeatureStore,
    TemporalFeatureSequence,
)


def create_sequence():
    """
    Create a deterministic feature sequence
    for testing.
    """

    features = np.arange(
        4 * 3 * 7,
        dtype=np.float32,
    ).reshape(
        4,
        3,
        7,
    )

    frame_mask = np.array(
        [
            True,
            True,
            True,
            True,
        ],
        dtype=bool,
    )

    keypoint_mask = np.ones(
        (
            4,
            3,
        ),
        dtype=bool,
    )

    frame_ids = (
        "100",
        "101",
        "102",
        "103",
    )

    return TemporalFeatureSequence(
        features=features,
        frame_mask=frame_mask,
        keypoint_mask=keypoint_mask,
        frame_ids=frame_ids,
    )


def test_feature_store_save_and_load(
    tmp_path,
):

    store = FeatureStore(
        tmp_path
    )

    sequence = create_sequence()

    path = store.save(
        video_id="video_001",
        track_id=1,
        sequence=sequence,
    )

    assert path.exists()

    loaded = store.load(
        video_id="video_001",
        track_id=1,
    )

    assert np.array_equal(
        loaded.features,
        sequence.features,
    )

    assert np.array_equal(
        loaded.frame_mask,
        sequence.frame_mask,
    )

    assert np.array_equal(
        loaded.keypoint_mask,
        sequence.keypoint_mask,
    )

    assert (
        loaded.frame_ids
        == sequence.frame_ids
    )


def test_feature_store_round_trips_keypoint_and_feature_order(tmp_path):
    store = FeatureStore(tmp_path)
    sequence = create_sequence()
    sequence.keypoint_types = (
        KeypointType.BEAK,
        KeypointType.HEAD,
        KeypointType.NECK,
    )
    sequence.feature_names = (
        "x",
        "y",
        "vx",
        "vy",
        "ax",
        "ay",
        "confidence",
    )

    store.save("video_schema", "track_1", sequence)
    loaded = store.load("video_schema", "track_1")

    assert loaded.keypoint_types == sequence.keypoint_types
    assert loaded.feature_names == sequence.feature_names


def test_feature_store_slice_preserves_feature_schema(tmp_path):
    store = FeatureStore(tmp_path)
    sequence = create_sequence()
    sequence.keypoint_types = (
        KeypointType.BEAK,
        KeypointType.HEAD,
        KeypointType.NECK,
    )
    sequence.feature_names = (
        "x", "y", "vx", "vy", "ax", "ay", "confidence",
    )
    store.save("video_schema", "track_1", sequence)

    sliced = store.load(
        "video_schema", "track_1", start_frame="101", end_frame="102"
    )

    assert sliced.keypoint_types == sequence.keypoint_types
    assert sliced.feature_names == sequence.feature_names
    assert sliced.frame_ids == ("101", "102")


def test_feature_store_rejects_boolean_node_features(tmp_path):
    store = FeatureStore(tmp_path)
    sequence = create_sequence()
    sequence.features = sequence.features.astype(bool)

    import pytest
    with pytest.raises(TypeError, match="node_features.*real numeric"):
        store.save("video_schema", "track_1", sequence)


def test_feature_store_rejects_non_binary_masks(tmp_path):
    store = FeatureStore(tmp_path)
    sequence = create_sequence()
    sequence.keypoint_mask = sequence.keypoint_mask.astype(np.int64)
    sequence.keypoint_mask[0, 0] = 2

    import pytest
    with pytest.raises(ValueError, match="keypoint_mask.*0/1"):
        store.save("video_schema", "track_1", sequence)


def test_feature_store_rejects_non_string_feature_names(tmp_path):
    store = FeatureStore(tmp_path)
    sequence = create_sequence()
    sequence.feature_names = ("x", "y", "vx", "vy", "ax", "ay", 7)

    import pytest
    with pytest.raises(TypeError, match="non-empty strings"):
        store.save("video_schema", "track_1", sequence)


def test_feature_store_rejects_noncanonical_keypoint_types(tmp_path):
    store = FeatureStore(tmp_path)
    sequence = create_sequence()
    sequence.keypoint_types = ("beak", "head", "neck")

    import pytest
    with pytest.raises(TypeError, match="KeypointType"):
        store.save("video_schema", "track_1", sequence)


def test_feature_store_exists(
    tmp_path,
):

    store = FeatureStore(
        tmp_path
    )

    sequence = create_sequence()

    assert not store.exists(
        "video_001",
        1,
    )

    store.save(
        "video_001",
        1,
        sequence,
    )

    assert store.exists(
        "video_001",
        1,
    )


def test_feature_store_delete(
    tmp_path,
):

    store = FeatureStore(
        tmp_path
    )

    sequence = create_sequence()

    store.save(
        "video_001",
        1,
        sequence,
    )

    assert store.exists(
        "video_001",
        1,
    )

    store.delete(
        "video_001",
        1,
    )

    assert not store.exists(
        "video_001",
        1,
    )


def test_feature_store_missing_file(
    tmp_path,
):

    store = FeatureStore(
        tmp_path
    )

    try:
        store.load(
            "video_001",
            1,
        )

        assert False, (
            "Expected FileNotFoundError"
        )

    except FileNotFoundError:
        pass


def test_feature_store_frame_slice(
    tmp_path,
):

    store = FeatureStore(
        tmp_path
    )

    sequence = create_sequence()

    store.save(
        "video_001",
        1,
        sequence,
    )

    sliced = store.load(
        video_id="video_001",
        track_id=1,
        start_frame=101,
        end_frame=102,
    )

    assert (
        sliced.features.shape
        == (2, 3, 7)
    )

    assert sliced.frame_ids == (
        "101",
        "102",
    )

    assert np.array_equal(
        sliced.features,
        sequence.features[1:3],
    )


def test_feature_store_supports_string_tracker_ids(tmp_path):
    store = FeatureStore(tmp_path)
    sequence = create_sequence()
    path = store.save("video_001", "track_abc", sequence)
    assert path.name == "track_abc.npz"
    loaded = store.load("video_001", "track_abc")
    assert np.array_equal(loaded.features, sequence.features)
    assert store.exists("video_001", "track_abc")
    store.delete("video_001", "track_abc")
    assert not store.exists("video_001", "track_abc")


def test_feature_store_rejects_path_traversal_identifiers(tmp_path):
    store = FeatureStore(tmp_path)
    sequence = create_sequence()
    for video_id, track_id in [("../outside", 1), ("video_001", "../outside")]:
        try:
            store.save(video_id, track_id, sequence)
            assert False, "Expected unsafe identifiers to be rejected."
        except ValueError:
            pass


def test_feature_store_accepts_string_frame_ids_for_slicing(tmp_path):
    store = FeatureStore(tmp_path)
    sequence = create_sequence()
    store.save("video_001", "track_1", sequence)
    sliced = store.load("video_001", "track_1", start_frame="101", end_frame="102")
    assert sliced.frame_ids == ("101", "102")
