# Graph ingestion contract

The training-facing graph representation is a temporal skeleton graph with:

- node features shaped `(T, V, F)`;
- shared spatial connectivity shaped `(2, E)`;
- optional frame and node masks;
- temporal edge attributes shaped `(T, E, D)`.

## Declaring the combined edge-feature contract

New NPZ feature archives and graph JSON records may declare:

- `edge_feature_names`: the exact ordered nine-channel contract;
- `node_feature_names`: optional names for the node-feature channels when they do not use the legacy canonical XY or seven-channel layout;
- `keypoint_order`: the exact ordered canonical `KeypointType` values corresponding to the graph's node dimension. When present, it must contain one unique known name per node; unknown names, duplicates, non-string values, and length mismatches are rejected by both JSON and NPZ-manifest ingestion.

The optional `keypoint_order` is preserved as sample metadata by both NPZ-manifest and graph-JSON loaders. It is required when anatomy-aware motion normalization is enabled for samples loaded from these formats. The order must identify each node exactly once and use the canonical `KeypointType` values; the normalizer will not infer anatomy from the number or position of nodes.

The in-memory contract is enforced as well as the file-ingestion
contract. Direct GraphSample construction validates any declared
keypoint_order against the graph's node count and node_feature_names
against its feature-channel dimension. A TemporalGraphSample requires each
frame to consistently declare the same ordered keypoints and feature channels.
The TemporalPyGDataset carries these declarations onto each PyG Data
object, and the temporal collator rejects batches that mix different or
partially declared schemas. The resulting TemporalBatch retains both ordered
schema fields, so the node and channel semantics remain inspectable after
padding and batching.

The edge-feature order is:

1. `relative_dx`
2. `relative_dy`
3. `distance`
4. `delta_vx`
5. `delta_vy`
6. `delta_ax`
7. `delta_ay`
8. `source_confidence`
9. `target_confidence`

When `edge_feature_names` is present, ingestion validates all of the following before constructing a training sample:

- exact channel names and ordering;
- expected `(T, E, 9)` shape;
- finite edge values;
- values match the canonical edge features recomputed from node features;
- invalid edges are zeroed consistently with the optional frame and node masks;
- edge topology is already canonical, deduplicated, and bidirectional.

Optional masks use `frame_mask[T]` and `node_mask[T,V]`. If omitted, all
frames and nodes are treated as valid. Masks must be boolean or real numeric
arrays containing only 0 and 1; complex-valued masks are rejected. Graph JSON
loading preserves the supplied mask values until validation.

All ingestion paths, including legacy inputs without edge metadata, reject
non-finite node and edge features. The in-memory `SkeletonGraph` and
`TemporalSkeletonGraph` validators enforce the same finite-value rule, so
constructing a `GraphSample` directly cannot bypass it. The PyG conversion
also rejects non-finite edge values rather than silently replacing them with
zeros. Edge arrays must have consistent temporal
and edge dimensions; an empty edge set is valid when represented as
`edge_index[2,0]`. For JSON with a declared edge contract, the missing
trailing edge-feature width of an empty nested list is recovered from
`edge_feature_names`.

The loader rejects a declared contract that fails any check. It does not silently reorder edges or attempt to guess how edge attributes should be remapped.

## Feature sequence archives and graph archives

The repository has two distinct NPZ contracts. `FeatureStore` writes temporal
feature-sequence archives with `features`, `frame_mask`, `keypoint_mask`,
`frame_ids`, optional `feature_names`, and optional canonical `keypoint_types`.
These archives are not directly interchangeable with the graph-feature NPZ
files consumed by `DatasetFactory`, which require `node_features`, `edge_index`,
and `edge_attr`.

Both graph construction paths now retain the node-channel names and anatomical
keypoint order on their in-memory graph objects. The flattened spatio-temporal
graph retains the same per-frame keypoint order and node-channel schema.
`GraphSample`, temporal legacy adapters, PyG conversion, and the temporal
collator can use these graph-native declarations when sample metadata does not
duplicate them.

NPZ graph ingestion validates the original stored dtypes before converting
features to float32. Boolean, string, and complex node or edge arrays are
rejected rather than silently coerced. Declared node/edge feature names must be
one-dimensional arrays of unique non-empty strings. The `FeatureStore` writer
and reader apply corresponding checks to feature-sequence archives.

The graph JSON interface currently provides a loader, not a graph JSON writer.
Accordingly, JSON ingestion tests establish loader validation and field
preservation; they do not claim a JSON serialization round-trip.

## Legacy compatibility

Archives and JSON graph records without `edge_feature_names` continue through
the legacy loading path. Their edge attributes are shape-checked and checked
for finite values, but are not interpreted as the new nine-channel contract.
This allows older experiments to remain readable while making new-format data
explicit and auditable.

New data exports should always include `edge_feature_names`. When `node_feature_names` is declared, its ordered names are carried with the sample and checked across the complete `TemporalPyGDataset`; mixing declared and undeclared node schemas, changing channel order, or changing the feature dimension is rejected. Legacy datasets that omit names consistently remain supported. The CVAT adapter and real-video export are still separate future work; this contract does not claim that a CVAT export has been integrated or validated.


## In-memory graph and PyG boundary

`SkeletonGraph` and `TemporalSkeletonGraph` also validate edge-index integer
dtypes and boolean/binary masks before downstream conversion. Temporal node
feature dimensions must be non-zero. This prevents direct in-memory
`GraphSample` construction from bypassing the dtype and mask checks that file
ingestion performs.

The temporal PyG path retains the shared spatial topology and temporal edge
attributes. Empty spatial edge sets are supported as `edge_index[2,0]` with
`edge_attr[T,0,D]`; the temporal collator and edge-aware GNN should preserve
these shapes without inventing self-edges.


The `TemporalBatch` boundary additionally verifies boolean mask dtypes,
finite node and edge tensors, and that each `edge_mask` is exactly derived
from the frame mask and both endpoint node masks. It checks that per-frame
PyG edge indices and edge attributes agree with the padded temporal tensors
and their masks before the model consumes them.


## Temporal observation and detection-mask semantics

`frame_mask[t]` indicates whether temporal step `t` is an observed frame that belongs to the sample. It does not indicate whether pose detection succeeded.

`node_mask[t, v]` indicates whether keypoint `v` has a usable observation at that frame. The effective node validity used downstream is the conjunction of the frame and node masks.

Consequently:

- An observed frame with no valid keypoints (`frame_mask[t] = true`, all `node_mask[t] = false`) is retained as a zero pooled spatial observation and is passed to the GRU. This preserves the fact that a video frame existed but pose evidence was unavailable.
- An unobserved or padded timestep (`frame_mask[t] = false`) is excluded from the GRU sequence, even if raw node-mask entries were set.
- Every sample must still contain at least one valid frame and at least one valid keypoint somewhere in its sequence.

This distinction prevents a pose-detection failure from being silently reinterpreted as a missing video frame. It is an explicit modeling choice; later experiments may compare alternative missing-observation handling, but the current baseline retains observed detection gaps as zero pooled inputs.
