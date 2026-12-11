from __future__ import annotations

import json

import numpy as np
import pytest

from chicken_behavior_lab.dataset import DatasetFactory
from chicken_behavior_lab.features.edge_contract import (
    EDGE_FEATURE_NAMES,
    build_combined_edge_features,
)
from chicken_behavior_lab.io.graph_json import GraphJsonLoader


def _arrays():
    nodes = np.asarray(
        [[[0, 0, 0, 0, 0, 0, 0.9],
          [1, 1, 0, 0, 0, 0, 0.8],
          [2, 0, 0, 0, 0, 0, 0.7]]],
        dtype=np.float32,
    )
    edges = np.asarray(
        [[0, 1, 1, 2], [1, 0, 2, 1]],
        dtype=np.int64,
    )
    attrs = build_combined_edge_features(nodes, edges)
    return nodes, edges, attrs


def _manifest(tmp_path, feature_file):
    path = tmp_path / "manifest.json"
    path.write_text(
        json.dumps({
            "dataset_version": "0.1.0",
            "samples": [{
                "sample_id": "s1",
                "track_id": "bird-1",
                "video_id": "video-1",
                "feature_file": feature_file,
                "label": "walking",
            }],
        }),
        encoding="utf-8",
    )
    return path


def test_dataset_factory_accepts_declared_canonical_nine_channel_contract(tmp_path):
    nodes, edges, attrs = _arrays()
    np.savez(
        tmp_path / "sample.npz",
        node_features=nodes,
        edge_index=edges,
        edge_attr=attrs,
        edge_feature_names=np.asarray(EDGE_FEATURE_NAMES),
    )

    samples = DatasetFactory(_manifest(tmp_path, "sample.npz")).build()

    assert len(samples) == 1
    assert samples[0].graph.edge_features.shape == (1, 4, 9)


def test_dataset_factory_preserves_declared_keypoint_order(tmp_path):
    nodes, edges, attrs = _arrays()
    keypoint_order = ("beak", "head", "neck")
    np.savez(
        tmp_path / "sample.npz",
        node_features=nodes,
        edge_index=edges,
        edge_attr=attrs,
        keypoint_order=np.asarray(keypoint_order),
    )

    samples = DatasetFactory(_manifest(tmp_path, "sample.npz")).build()

    assert samples[0].metadata["keypoint_order"] == keypoint_order
    assert samples[0].graph.keypoint_types == keypoint_order


@pytest.mark.parametrize(
    "invalid_nodes",
    [
        np.ones((1, 3, 7), dtype=bool),
        np.full((1, 3, 7), "1.0", dtype="<U3"),
        np.ones((1, 3, 7), dtype=np.complex64),
    ],
    ids=["boolean", "numeric-strings", "complex"],
)
def test_dataset_factory_rejects_coercible_npz_node_features(tmp_path, invalid_nodes):
    _, edges, attrs = _arrays()
    np.savez(
        tmp_path / "sample.npz",
        node_features=invalid_nodes,
        edge_index=edges,
        edge_attr=attrs,
    )

    with pytest.raises(TypeError, match="node_features.*real numeric"):
        DatasetFactory(_manifest(tmp_path, "sample.npz")).build()


@pytest.mark.parametrize(
    "invalid_edges",
    [
        np.ones((1, 4, 9), dtype=bool),
        np.full((1, 4, 9), "1.0", dtype="<U3"),
        np.ones((1, 4, 9), dtype=np.complex64),
    ],
    ids=["boolean", "numeric-strings", "complex"],
)
def test_dataset_factory_rejects_coercible_npz_edge_features(tmp_path, invalid_edges):
    nodes, edges, _ = _arrays()
    np.savez(
        tmp_path / "sample.npz",
        node_features=nodes,
        edge_index=edges,
        edge_attr=invalid_edges,
    )

    with pytest.raises(TypeError, match="edge_features.*real numeric"):
        DatasetFactory(_manifest(tmp_path, "sample.npz")).build()


@pytest.mark.parametrize(
    "field,invalid_names",
    [
        ("node_feature_names", np.asarray([1, 2, 3], dtype=np.int64)),
        ("edge_feature_names", np.asarray([1, 2, 3], dtype=np.int64)),
    ],
)
def test_dataset_factory_rejects_non_string_npz_feature_names(tmp_path, field, invalid_names):
    nodes, edges, attrs = _arrays()
    payload = {
        "node_features": nodes,
        "edge_index": edges,
        "edge_attr": attrs,
    }
    payload[field] = invalid_names
    np.savez(tmp_path / "sample.npz", **payload)

    with pytest.raises(TypeError, match=field):
        DatasetFactory(_manifest(tmp_path, "sample.npz")).build()


def test_dataset_factory_preserves_node_feature_names(tmp_path):
    nodes, edges, attrs = _arrays()
    node_names = ("x", "y", "vx", "vy", "ax", "ay", "confidence")
    np.savez(
        tmp_path / "sample.npz",
        node_features=nodes,
        edge_index=edges,
        edge_attr=attrs,
        edge_feature_names=np.asarray(EDGE_FEATURE_NAMES),
        node_feature_names=np.asarray(node_names),
    )

    sample = DatasetFactory(_manifest(tmp_path, "sample.npz")).build()[0]

    assert sample.metadata["node_feature_names"] == node_names
    assert sample.graph.feature_names == node_names


def test_dataset_factory_rejects_declared_edge_feature_dimension_mismatch(tmp_path):
    nodes, edges, _ = _arrays()
    np.savez(
        tmp_path / "sample.npz",
        node_features=nodes,
        edge_index=edges,
        edge_attr=np.zeros((1, 4, 8), dtype=np.float32),
        edge_feature_names=np.asarray(EDGE_FEATURE_NAMES),
    )

    with pytest.raises(ValueError, match="requires edge_features shape"):
        DatasetFactory(_manifest(tmp_path, "sample.npz")).build()


def test_dataset_factory_rejects_noncanonical_declared_topology(tmp_path):
    nodes, _, _ = _arrays()
    directed_edges = np.asarray([[0, 1], [1, 2]], dtype=np.int64)
    attrs = build_combined_edge_features(nodes, directed_edges)
    np.savez(
        tmp_path / "sample.npz",
        node_features=nodes,
        edge_index=directed_edges,
        edge_attr=attrs,
        edge_feature_names=np.asarray(EDGE_FEATURE_NAMES),
    )

    with pytest.raises(ValueError, match="canonical, deduplicated"):
        DatasetFactory(_manifest(tmp_path, "sample.npz")).build()


def _graph_json_payload(
    edge_index, edge_features, edge_feature_names, *, frame_mask=None, node_mask=None
):
    nodes, _, _ = _arrays()
    graph = {
        "node_features": nodes.tolist(),
        "edge_index": edge_index.tolist(),
        "edge_features": edge_features.tolist(),
        "edge_feature_names": list(edge_feature_names),
    }
    if frame_mask is not None:
        graph["frame_mask"] = np.asarray(frame_mask).tolist()
    if node_mask is not None:
        graph["node_mask"] = np.asarray(node_mask).tolist()
    return {
        "sample_id": "json-s1",
        "label": 0,
        "behavior_id": "walking",
        "graph": graph,
    }


def test_graph_json_loader_validates_declared_combined_edge_contract(tmp_path):
    nodes, edges, attrs = _arrays()
    path = tmp_path / "sample.json"
    path.write_text(
        json.dumps(_graph_json_payload(edges, attrs, EDGE_FEATURE_NAMES)),
        encoding="utf-8",
    )

    samples = GraphJsonLoader().load(path)

    assert len(samples) == 1
    assert samples[0].graph.edge_feature_dimension == 9


@pytest.mark.parametrize(
    "invalid_label",
    [True, 1.5, "1", None],
    ids=["boolean", "fractional", "numeric-string", "null"],
)
def test_graph_json_loader_rejects_non_integer_labels(tmp_path, invalid_label):
    nodes, edges, attrs = _arrays()
    payload = _graph_json_payload(edges, attrs, EDGE_FEATURE_NAMES)
    payload["label"] = invalid_label
    path = tmp_path / "invalid-label.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(TypeError, match="label.*JSON integer"):
        GraphJsonLoader().load(path)


def test_graph_json_loader_preserves_declared_keypoint_order(tmp_path):
    nodes, edges, attrs = _arrays()
    payload = _graph_json_payload(edges, attrs, EDGE_FEATURE_NAMES)
    keypoint_order = ("beak", "head", "neck")
    payload["graph"]["keypoint_order"] = list(keypoint_order)
    path = tmp_path / "keypoint-order.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    samples = GraphJsonLoader().load(path)

    assert samples[0].metadata["keypoint_order"] == keypoint_order


def test_graph_json_loader_attaches_declared_node_schema_to_graph(tmp_path):
    nodes, edges, attrs = _arrays()
    node_names = ("x", "y", "vx", "vy", "ax", "ay", "confidence")
    keypoint_order = ("beak", "head", "neck")
    payload = _graph_json_payload(edges, attrs, EDGE_FEATURE_NAMES)
    payload["graph"]["node_feature_names"] = list(node_names)
    payload["graph"]["keypoint_order"] = list(keypoint_order)
    path = tmp_path / "schema.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    sample = GraphJsonLoader().load(path)[0]

    assert sample.graph.feature_names == node_names
    assert sample.graph.keypoint_types == keypoint_order
    assert sample.metadata["node_feature_names"] == node_names
    assert sample.metadata["keypoint_order"] == keypoint_order


def test_graph_json_loader_rejects_noncanonical_declared_topology(tmp_path):
    nodes, _, _ = _arrays()
    directed_edges = np.asarray([[0, 1], [1, 2]], dtype=np.int64)
    attrs = build_combined_edge_features(nodes, directed_edges)
    path = tmp_path / "sample.json"
    path.write_text(
        json.dumps(_graph_json_payload(directed_edges, attrs, EDGE_FEATURE_NAMES)),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="canonical, deduplicated"):
        GraphJsonLoader().load(path)


def test_dataset_factory_rejects_edge_values_that_disagree_with_node_features(tmp_path):
    nodes, edges, attrs = _arrays()
    attrs = attrs.copy()
    attrs[0, 0, 0] += 0.25
    np.savez(
        tmp_path / "sample.npz",
        node_features=nodes,
        edge_index=edges,
        edge_attr=attrs,
        edge_feature_names=np.asarray(EDGE_FEATURE_NAMES),
    )

    with pytest.raises(ValueError, match="do not match the canonical combined"):
        DatasetFactory(_manifest(tmp_path, "sample.npz")).build()



def test_dataset_factory_accepts_masked_edges_zeroed_by_graph_builder(tmp_path):
    nodes, edges, attrs = _arrays()
    frame_mask = np.asarray([True])
    node_mask = np.asarray([[True, False, True]])
    masked_attrs = attrs.copy()
    edge_valid = frame_mask[:, None] & node_mask[:, edges[0]] & node_mask[:, edges[1]]
    masked_attrs[~edge_valid] = 0.0
    np.savez(
        tmp_path / "sample.npz",
        node_features=nodes,
        edge_index=edges,
        edge_attr=masked_attrs,
        edge_feature_names=np.asarray(EDGE_FEATURE_NAMES),
        frame_mask=frame_mask,
        node_mask=node_mask,
    )

    samples = DatasetFactory(_manifest(tmp_path, "sample.npz")).build()

    assert len(samples) == 1
    assert np.array_equal(samples[0].graph.node_mask, node_mask)
    assert np.array_equal(samples[0].graph.edge_features, masked_attrs)


def test_graph_json_loader_accepts_masked_edges_zeroed_by_graph_builder(tmp_path):
    nodes, edges, attrs = _arrays()
    frame_mask = np.asarray([True])
    node_mask = np.asarray([[True, False, True]])
    masked_attrs = attrs.copy()
    edge_valid = frame_mask[:, None] & node_mask[:, edges[0]] & node_mask[:, edges[1]]
    masked_attrs[~edge_valid] = 0.0
    path = tmp_path / "masked.json"
    path.write_text(
        json.dumps(_graph_json_payload(
            edges, masked_attrs, EDGE_FEATURE_NAMES,
            frame_mask=frame_mask, node_mask=node_mask,
        )),
        encoding="utf-8",
    )

    samples = GraphJsonLoader().load(path)

    assert len(samples) == 1
    assert np.array_equal(samples[0].graph.node_mask, node_mask)
    assert np.array_equal(samples[0].graph.edge_features, masked_attrs)


def test_declared_edge_contract_rejects_malformed_mask_shape(tmp_path):
    nodes, edges, attrs = _arrays()
    np.savez(
        tmp_path / "sample.npz",
        node_features=nodes,
        edge_index=edges,
        edge_attr=attrs,
        edge_feature_names=np.asarray(EDGE_FEATURE_NAMES),
        node_mask=np.ones((1, 2), dtype=bool),
    )

    with pytest.raises(ValueError, match="node_mask must have shape"):
        DatasetFactory(_manifest(tmp_path, "sample.npz")).build()



def test_dataset_factory_rejects_fractional_edge_indices_before_integer_cast(tmp_path):
    nodes, edges, attrs = _arrays()
    fractional_edges = edges.astype(np.float64)
    fractional_edges[0, 0] = 0.5
    np.savez(
        tmp_path / "sample.npz",
        node_features=nodes,
        edge_index=fractional_edges,
        edge_attr=attrs,
        edge_feature_names=np.asarray(EDGE_FEATURE_NAMES),
    )

    with pytest.raises(ValueError, match="edge_index must contain integer-valued"):
        DatasetFactory(_manifest(tmp_path, "sample.npz")).build()


def test_dataset_factory_rejects_non_binary_masks_before_bool_cast(tmp_path):
    nodes, edges, attrs = _arrays()
    np.savez(
        tmp_path / "sample.npz",
        node_features=nodes,
        edge_index=edges,
        edge_attr=attrs,
        edge_feature_names=np.asarray(EDGE_FEATURE_NAMES),
        node_mask=np.asarray([[1, 2, 1]]),
    )

    with pytest.raises(ValueError, match="node_mask must contain only boolean or 0/1"):
        DatasetFactory(_manifest(tmp_path, "sample.npz")).build()


def test_dataset_factory_rejects_non_finite_node_features(tmp_path):
    nodes, edges, attrs = _arrays()
    nodes[0, 1, 0] = np.nan
    np.savez(
        tmp_path / "sample.npz",
        node_features=nodes,
        edge_index=edges,
        edge_attr=attrs,
        edge_feature_names=np.asarray(EDGE_FEATURE_NAMES),
    )

    with pytest.raises(ValueError, match="node_features must contain only finite"):
        DatasetFactory(_manifest(tmp_path, "sample.npz")).build()


def test_graph_json_loader_rejects_fractional_edge_indices(tmp_path):
    nodes, edges, attrs = _arrays()
    fractional_edges = edges.astype(np.float64)
    fractional_edges[0, 0] = 0.5
    payload = _graph_json_payload(fractional_edges, attrs, EDGE_FEATURE_NAMES)
    path = tmp_path / "fractional.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="edge_index must contain integer-valued"):
        GraphJsonLoader().load(path)


def test_graph_json_loader_rejects_non_binary_masks(tmp_path):
    nodes, edges, attrs = _arrays()
    payload = _graph_json_payload(
        edges, attrs, EDGE_FEATURE_NAMES, node_mask=np.asarray([[1, 2, 1]])
    )
    path = tmp_path / "bad-mask.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="node_mask must contain only boolean or 0/1"):
        GraphJsonLoader().load(path)


def test_graph_json_loader_rejects_non_finite_node_features(tmp_path):
    nodes, edges, attrs = _arrays()
    nodes[0, 1, 0] = np.inf
    payload = _graph_json_payload(edges, attrs, EDGE_FEATURE_NAMES)
    payload["graph"]["node_features"] = nodes.tolist()
    path = tmp_path / "non-finite.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="node_features must contain only finite"):
        GraphJsonLoader().load(path)



def test_dataset_factory_accepts_empty_edge_set_with_explicit_shape(tmp_path):
    nodes, _, _ = _arrays()
    empty_edges = np.empty((2, 0), dtype=np.int64)
    empty_attrs = np.empty((1, 0, len(EDGE_FEATURE_NAMES)), dtype=np.float32)
    np.savez(
        tmp_path / "sample.npz",
        node_features=nodes,
        edge_index=empty_edges,
        edge_attr=empty_attrs,
        edge_feature_names=np.asarray(EDGE_FEATURE_NAMES),
    )

    samples = DatasetFactory(_manifest(tmp_path, "sample.npz")).build()

    assert len(samples) == 1
    assert samples[0].graph.edge_index.shape == (2, 0)
    assert samples[0].graph.edge_features.shape == (1, 0, 9)


@pytest.mark.parametrize(
    "nodes",
    [
        np.empty((0, 3, 7), dtype=np.float32),
        np.empty((1, 0, 7), dtype=np.float32),
        np.empty((1, 3, 0), dtype=np.float32),
    ],
    ids=["zero-frames", "zero-keypoints", "zero-feature-channels"],
)
def test_dataset_factory_rejects_empty_node_feature_dimensions(tmp_path, nodes):
    _, edges, attrs = _arrays()
    np.savez(
        tmp_path / "sample.npz",
        node_features=nodes,
        edge_index=edges,
        edge_attr=attrs,
        edge_feature_names=np.asarray(EDGE_FEATURE_NAMES),
    )

    with pytest.raises(ValueError, match="non-zero T, V, and F"):
        DatasetFactory(_manifest(tmp_path, "sample.npz")).build()



def test_dataset_factory_rejects_non_finite_legacy_edge_features(tmp_path):
    nodes, edges, attrs = _arrays()
    attrs = attrs.copy()
    attrs[0, 0, 0] = np.nan
    np.savez(
        tmp_path / "legacy.npz",
        node_features=nodes,
        edge_index=edges,
        edge_attr=attrs,
    )

    with pytest.raises(ValueError, match="edge_features must contain only finite"):
        DatasetFactory(_manifest(tmp_path, "legacy.npz")).build()


def test_graph_json_loader_rejects_non_finite_legacy_edge_features(tmp_path):
    nodes, edges, attrs = _arrays()
    attrs = attrs.copy()
    attrs[0, 0, 0] = np.inf
    payload = _graph_json_payload(edges, attrs, EDGE_FEATURE_NAMES)
    payload["graph"].pop("edge_feature_names")
    path = tmp_path / "legacy-non-finite.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="edge_features must contain only finite"):
        GraphJsonLoader().load(path)


def test_dataset_factory_rejects_complex_masks(tmp_path):
    nodes, edges, attrs = _arrays()
    np.savez(
        tmp_path / "sample.npz",
        node_features=nodes,
        edge_index=edges,
        edge_attr=attrs,
        node_mask=np.asarray([[1 + 0j, 1 + 0j, 0 + 0j]]),
    )

    with pytest.raises(ValueError, match="binary real numeric"):
        DatasetFactory(_manifest(tmp_path, "sample.npz")).build()


def test_graph_json_loader_accepts_empty_declared_edge_set(tmp_path):
    nodes, _, _ = _arrays()
    empty_edges = np.empty((2, 0), dtype=np.int64)
    empty_attrs = np.empty((1, 0, len(EDGE_FEATURE_NAMES)), dtype=np.float32)
    path = tmp_path / "empty-edges.json"
    path.write_text(
        json.dumps(_graph_json_payload(empty_edges, empty_attrs, EDGE_FEATURE_NAMES)),
        encoding="utf-8",
    )

    samples = GraphJsonLoader().load(path)

    assert len(samples) == 1
    assert samples[0].graph.edge_index.shape == (2, 0)
    assert samples[0].graph.edge_features.shape == (1, 0, 9)

@pytest.mark.parametrize("field,value", [
    ("sample_id", None),
    ("sample_id", 12),
    ("behavior_id", False),
    ("behavior_id", 3),
])
def test_graph_json_loader_rejects_non_string_sample_identifiers(tmp_path, field, value):
    nodes, edges, attrs = _arrays()
    payload = _graph_json_payload(edges, attrs, EDGE_FEATURE_NAMES)
    payload[field] = value
    path = tmp_path / "invalid-identifier.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(TypeError, match=field):
        GraphJsonLoader().load(path)


@pytest.mark.parametrize("metadata", [["pair", "value"], "not-an-object", 3])
def test_graph_json_loader_rejects_non_object_metadata(tmp_path, metadata):
    nodes, edges, attrs = _arrays()
    payload = _graph_json_payload(edges, attrs, EDGE_FEATURE_NAMES)
    payload["metadata"] = metadata
    path = tmp_path / "invalid-metadata.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(TypeError, match="metadata.*JSON object"):
        GraphJsonLoader().load(path)


@pytest.mark.parametrize("field,value", [
    ("node_features", [[[True, 0, 0, 0, 0, 0, 0.9],
                        [1, 1, 0, 0, 0, 0, 0.8],
                        [2, 0, 0, 0, 0, 0, 0.7]]]),
    ("node_features", [[["0", 0, 0, 0, 0, 0, 0.9],
                        [1, 1, 0, 0, 0, 0, 0.8],
                        [2, 0, 0, 0, 0, 0, 0.7]]]),
])
def test_graph_json_loader_rejects_coercible_node_feature_values(tmp_path, field, value):
    nodes, edges, attrs = _arrays()
    payload = _graph_json_payload(edges, attrs, EDGE_FEATURE_NAMES)
    payload["graph"][field] = value
    path = tmp_path / "coercible-node-values.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(TypeError, match="node_features.*JSON numbers"):
        GraphJsonLoader().load(path)


def test_graph_json_loader_rejects_non_object_metadata_before_conversion(tmp_path):
    nodes, edges, attrs = _arrays()
    payload = _graph_json_payload(edges, attrs, EDGE_FEATURE_NAMES)
    payload["metadata"] = [["video_id", "video-1"]]
    path = tmp_path / "metadata-pairs.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(TypeError, match="metadata.*JSON object"):
        GraphJsonLoader().load(path)


@pytest.mark.parametrize("field,value", [
    ("node_feature_names", ["x", 1, "vx"]),
    ("keypoint_order", ["beak", None, "neck"]),
    ("keypoint_order", ["beak", "beak", "neck"]),
])
def test_graph_json_loader_rejects_invalid_name_sequences(tmp_path, field, value):
    nodes, edges, attrs = _arrays()
    payload = _graph_json_payload(edges, attrs, EDGE_FEATURE_NAMES)
    payload["graph"][field] = value
    path = tmp_path / "invalid-names.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises((TypeError, ValueError), match=field):
        GraphJsonLoader().load(path)


@pytest.mark.parametrize("invalid_value", [True, "0.25"])
def test_graph_json_loader_rejects_coercible_edge_feature_values(tmp_path, invalid_value):
    nodes, edges, attrs = _arrays()
    payload = _graph_json_payload(edges, attrs, EDGE_FEATURE_NAMES)
    payload["graph"]["edge_features"][0][0][0] = invalid_value
    path = tmp_path / "coercible-edge-values.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(TypeError, match="edge_features.*JSON numbers"):
        GraphJsonLoader().load(path)


def test_graph_json_loader_rejects_boolean_mixed_with_integer_edge_indices(tmp_path):
    nodes, edges, attrs = _arrays()
    payload = _graph_json_payload(edges, attrs, EDGE_FEATURE_NAMES)
    payload["graph"]["edge_index"][0][0] = True
    path = tmp_path / "boolean-edge-index.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="edge_index.*booleans"):
        GraphJsonLoader().load(path)


@pytest.mark.parametrize(
    "field,value,error",
    [
        ("node_feature_names", ["x"], "node_feature_names length"),
        ("keypoint_order", ["beak"], "keypoint_order length"),
    ],
)
def test_graph_json_loader_rejects_misaligned_feature_and_keypoint_names(
    tmp_path, field, value, error
):
    nodes, edges, attrs = _arrays()
    payload = _graph_json_payload(edges, attrs, EDGE_FEATURE_NAMES)
    payload["graph"][field] = value
    path = tmp_path / "misaligned-names.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match=error):
        GraphJsonLoader().load(path)


@pytest.mark.parametrize(
    "keypoint_order,error",
    [
        (["beak", "head", "unknown"], "unknown canonical keypoint"),
        (["beak", "head", "head"], "exactly once"),
        (["beak", "head"], "length must match"),
        (["beak", 2, "neck"], "only non-empty strings"),
    ],
)
def test_graph_json_loader_rejects_invalid_keypoint_order(tmp_path, keypoint_order, error):
    nodes, edges, attrs = _arrays()
    payload = _graph_json_payload(edges, attrs, EDGE_FEATURE_NAMES)
    payload["graph"]["keypoint_order"] = keypoint_order
    path = tmp_path / "invalid-keypoint-order.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises((TypeError, ValueError), match=error):
        GraphJsonLoader().load(path)


@pytest.mark.parametrize(
    "keypoint_order,error",
    [
        (["beak", "head", "unknown"], "unknown canonical keypoint"),
        (["beak", "head", "head"], "exactly once"),
        (["beak", "head"], "length must match"),
    ],
)
def test_dataset_factory_rejects_invalid_keypoint_order(tmp_path, keypoint_order, error):
    nodes, edges, attrs = _arrays()
    np.savez(
        tmp_path / "sample.npz",
        node_features=nodes,
        edge_index=edges,
        edge_attr=attrs,
        keypoint_order=np.asarray(keypoint_order),
    )

    with pytest.raises(ValueError, match=error):
        DatasetFactory(_manifest(tmp_path, "sample.npz")).build()
