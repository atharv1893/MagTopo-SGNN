import os
import time
from collections import defaultdict

import numpy as np
import torch


DATA_DIR = "./data_processed"
NUM_BINS = 8
MAX_SUBGRAPH_NODES = 120
FILTRATION_HORIZON = 1.0


def extract_2hop_causal_subgraph(
    adj_out, adj_in, u: int, v: int, max_nodes: int = MAX_SUBGRAPH_NODES
):
    """Extract a deterministic 2-hop enclosing subgraph from history G_<t."""
    nodes = {u, v}
    hop1_scores = defaultdict(float)

    for target in (u, v):
        for nbr, weight in adj_out[target].items():
            if nbr not in nodes:
                hop1_scores[nbr] = max(hop1_scores[nbr], abs(weight))
        for nbr, weight in adj_in[target].items():
            if nbr not in nodes:
                hop1_scores[nbr] = max(hop1_scores[nbr], abs(weight))

    for nbr in sorted(hop1_scores, key=lambda x: (-hop1_scores[x], x)):
        if len(nodes) >= max_nodes:
            break
        nodes.add(nbr)

    if len(nodes) < max_nodes:
        hop2_scores = defaultdict(float)
        # Sorting makes candidate collection deterministic as well.
        for mid in sorted(nodes):
            for nbr, weight in adj_out[mid].items():
                if nbr not in nodes:
                    hop2_scores[nbr] = max(hop2_scores[nbr], abs(weight))
            for nbr, weight in adj_in[mid].items():
                if nbr not in nodes:
                    hop2_scores[nbr] = max(hop2_scores[nbr], abs(weight))

        for nbr in sorted(hop2_scores, key=lambda x: (-hop2_scores[x], x)):
            if len(nodes) >= max_nodes:
                break
            nodes.add(nbr)

    sub_nodes = sorted(nodes)
    local_map = {global_id: local_id for local_id, global_id in enumerate(sub_nodes)}
    sub_edges = []

    for a in sub_nodes:
        for b, weight in adj_out[a].items():
            if b in local_map:
                sub_edges.append((local_map[a], local_map[b], float(weight)))

    return len(sub_nodes), sub_edges


def _simplex_boundary(face_ids):
    """Encode a Z2 boundary as an integer bitset."""
    boundary = 0
    for face_id in face_ids:
        boundary ^= 1 << face_id
    return boundary


def compute_exact_flag_intervals(
    num_v: int, undirected_filt_edges: list, horizon: float = FILTRATION_HORIZON
):
    """
    Compute H0 and H1 persistence on the 2-skeleton of the flag complex.

    Uses the standard left-to-right Z2 persistence reduction over ALL vertices,
    edges and triangles. This is important: reducing triangle boundaries alone
    in the raw edge basis can incorrectly pair a triangle with a spanning-tree
    edge and does not, in general, recover H1 persistence pairings.

    Intervals that remain alive at `horizon` are right-censored and are recorded
    with death=horizon. Vertices are born at filtration 0. A simplex enters at
    the maximum filtration value of its faces.
    """
    if num_v < 0:
        raise ValueError("num_v must be non-negative")
    if horizon <= 0:
        raise ValueError("horizon must be positive")
    if num_v == 0:
        return [], [], 0

    # Collapse multiple records for an undirected pair to its earliest
    # filtration entry. Input is expected to be a signed-view edge list.
    edge_filtration = {}
    for a, b, filtration in undirected_filt_edges:
        a, b = int(a), int(b)
        filtration = float(filtration)
        if a == b:
            continue
        if not (0.0 <= filtration <= horizon + 1e-8):
            raise ValueError(f"Filtration value {filtration} outside [0, {horizon}]")
        if not (0 <= a < num_v and 0 <= b < num_v):
            raise ValueError("Edge endpoint outside local vertex range")
        key = (min(a, b), max(a, b))
        edge_filtration[key] = min(edge_filtration.get(key, float("inf")), filtration)

    edges = [
        (a, b, filtration)
        for (a, b), filtration in edge_filtration.items()
    ]
    edges.sort(key=lambda item: (item[2], item[0], item[1]))
    num_edges = len(edges)

    # Build the 1-skeleton adjacency for clique/triangle enumeration.
    adjacency = [set() for _ in range(num_v)]
    edge_lookup = {}
    for edge_id, (a, b, filtration) in enumerate(edges):
        adjacency[a].add(b)
        adjacency[b].add(a)
        edge_lookup[(a, b)] = (filtration, edge_id)

    # Enumerate each 3-clique exactly once. Its filtration is the maximum
    # filtration of its three edges, ensuring face-before-coface ordering.
    triangles = []
    for a in range(num_v):
        higher_neighbors = sorted(b for b in adjacency[a] if b > a)
        for pos, b in enumerate(higher_neighbors):
            for c in higher_neighbors[pos + 1:]:
                if c in adjacency[b]:
                    f_ab, _ = edge_lookup[(a, b)]
                    f_ac, _ = edge_lookup[(a, c)]
                    f_bc, _ = edge_lookup[(b, c)]
                    triangles.append((max(f_ab, f_ac, f_bc), a, b, c))

    triangles.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
    num_triangles = len(triangles)

    # Global simplex order: filtration first, then dimension, then canonical
    # vertex tuple. Thus faces precede cofaces when filtration values tie.
    simplices = []
    for vertex in range(num_v):
        simplices.append((0.0, 0, (vertex,)))
    for a, b, filtration in edges:
        simplices.append((filtration, 1, (a, b)))
    for filtration, a, b, c in triangles:
        simplices.append((filtration, 2, (a, b, c)))

    # The construction above is already grouped by dimension, not globally
    # ordered by filtration. Sort globally and retain a simplex->index map.
    simplices.sort(key=lambda item: (item[0], item[1], item[2]))
    simplex_index = {
        (dimension, vertices): index
        for index, (_, dimension, vertices) in enumerate(simplices)
    }

    # Boundary matrix reduction over F_2. `pivot_to_reduced_col` stores the
    # reduced column for each pivot row.
    pivot_to_reduced_col = {}
    paired_births = {}  # birth simplex index -> death filtration
    positive_births = []  # indices of simplices whose reduced boundary is zero

    for col_index, (filtration, dimension, vertices) in enumerate(simplices):
        if dimension == 0:
            boundary = 0
        elif dimension == 1:
            a, b = vertices
            boundary = _simplex_boundary(
                [
                    simplex_index[(0, (a,))],
                    simplex_index[(0, (b,))],
                ]
            )
        else:
            a, b, c = vertices
            boundary = _simplex_boundary(
                [
                    simplex_index[(1, (a, b))],
                    simplex_index[(1, (a, c))],
                    simplex_index[(1, (b, c))],
                ]
            )

        while boundary:
            low = boundary.bit_length() - 1
            previous = pivot_to_reduced_col.get(low)
            if previous is None:
                break
            boundary ^= previous

        if boundary == 0:
            # A zero reduced boundary creates a homology class (dimension
            # equals the dimension of this simplex).
            positive_births.append(col_index)
        else:
            low = boundary.bit_length() - 1
            pivot_to_reduced_col[low] = boundary
            paired_births[low] = filtration

    h0_intervals = []
    h1_intervals = []

    for birth_index in positive_births:
        birth_filtration, dimension, _ = simplices[birth_index]
        death_filtration = paired_births.get(birth_index, horizon)
        # Numerical guard for filtration ties.
        death_filtration = max(float(birth_filtration), float(death_filtration))
        interval = (float(birth_filtration), min(float(death_filtration), horizon))
        if dimension == 0:
            h0_intervals.append(interval)
        elif dimension == 1:
            h1_intervals.append(interval)

    # Every vertex creates one H0 class; this is a useful internal invariant.
    if len(h0_intervals) != num_v:
        raise RuntimeError(
            f"H0 interval count mismatch: expected {num_v}, got {len(h0_intervals)}"
        )

    # Betti numbers at the terminal complex provide a useful consistency check.
    # Count only classes still alive at the horizon (including zero-length
    # intervals at the horizon, which are not present in this data's filtration).
    num_surviving_h0 = sum(death >= horizon - 1e-10 for _, death in h0_intervals)
    num_surviving_h1 = sum(death >= horizon - 1e-10 for _, death in h1_intervals)
    rank_d1 = num_v - num_surviving_h0
    rank_d2 = len(h1_intervals) - num_surviving_h1
    beta2 = num_triangles - rank_d2
    euler_lhs = num_v - num_edges + num_triangles
    euler_rhs = num_surviving_h0 - num_surviving_h1 + beta2
    if euler_lhs != euler_rhs:
        raise RuntimeError(
            f"Euler-Poincare check failed: lhs={euler_lhs}, rhs={euler_rhs}"
        )

    return h0_intervals, h1_intervals, num_triangles


def vectorize_flag_persistence(
    num_v: int, undirected_filt_edges: list, num_bins: int = NUM_BINS
):
    """
    Convert horizon-capped H0/H1 intervals into 2*num_bins+12 features:
    H0 lifetime histogram, H1 lifetime histogram, and 12 summary statistics.
    """
    out_dim = 2 * num_bins + 12
    if num_v == 0:
        return np.zeros(out_dim, dtype=np.float32)

    h0_intervals, h1_intervals, num_triangles = compute_exact_flag_intervals(
        num_v, undirected_filt_edges
    )

    h0_lifetimes = np.asarray(
        [max(0.0, death - birth) for birth, death in h0_intervals],
        dtype=np.float32,
    )
    h1_lifetimes = np.asarray(
        [max(0.0, death - birth) for birth, death in h1_intervals],
        dtype=np.float32,
    )

    # Since all actual edge/triangle filtrations are <=0.9 for ratings in
    # [-10,10], death==1 denotes a right-censored interval in this application.
    h0_finite = np.asarray(
        [death - birth for birth, death in h0_intervals if death < 1.0 - 1e-8],
        dtype=np.float32,
    )
    num_surviving_h0 = sum(
        1 for _, death in h0_intervals if death >= 1.0 - 1e-8
    )
    num_essential_h1 = sum(
        1 for _, death in h1_intervals if death >= 1.0 - 1e-8
    )

    h0_hist, _ = np.histogram(h0_lifetimes, bins=num_bins, range=(0.0, 1.00001))
    h1_hist, _ = np.histogram(h1_lifetimes, bins=num_bins, range=(0.0, 1.00001))
    scale = float(max(1, num_v))
    h0_hist = (h0_hist / scale).astype(np.float32)
    h1_hist = (h1_hist / scale).astype(np.float32)

    if h1_lifetimes.sum() > 1e-12:
        probabilities = h1_lifetimes / h1_lifetimes.sum()
        probabilities = probabilities[probabilities > 0]
        h1_entropy = float(-np.sum(probabilities * np.log(probabilities + 1e-12)))
    else:
        h1_entropy = 0.0

    h1_births = np.asarray([birth for birth, _ in h1_intervals], dtype=np.float32)
    stats = np.asarray(
        [
            len(h0_finite) / scale,
            float(h0_finite.mean()) if len(h0_finite) else 0.0,
            float(h0_lifetimes.mean()) if len(h0_lifetimes) else 0.0,
            num_surviving_h0 / scale,
            len(h1_lifetimes) / scale,
            num_essential_h1 / scale,
            float(h1_lifetimes.mean()) if len(h1_lifetimes) else 0.0,
            float(h1_lifetimes.max()) if len(h1_lifetimes) else 0.0,
            float(h1_lifetimes.sum()) / scale,
            float(h1_births.mean()) if len(h1_births) else 0.0,
            h1_entropy,
            num_triangles / scale,
        ],
        dtype=np.float32,
    )
    result = np.concatenate([h0_hist, h1_hist, stats], axis=0)
    if result.shape != (out_dim,):
        raise RuntimeError(f"Unexpected persistence vector shape: {result.shape}")
    return result


def run_synthetic_tda_tests():
    """Eight canonical graph tests for exact H0/H1 persistence."""
    print("=" * 74)
    print("MILESTONE 3: EXACT FLAG PERSISTENCE SYNTHETIC VERIFICATION")
    print("=" * 74)

    def assert_intervals(got, expected, tol=1e-6):
        got_sorted = sorted(got)
        expected_sorted = sorted(expected)
        assert len(got_sorted) == len(expected_sorted), (
            f"Count mismatch: got {got_sorted} vs expected {expected_sorted}"
        )
        for actual, target in zip(got_sorted, expected_sorted):
            assert abs(actual[0] - target[0]) < tol and abs(actual[1] - target[1]) < tol, (
                f"Interval mismatch: {actual} vs {target}"
            )

    # 1. One isolated vertex.
    h0, h1, triangles = compute_exact_flag_intervals(1, [])
    assert_intervals(h0, [(0.0, 1.0)])
    assert_intervals(h1, [])
    assert triangles == 0

    # 2. Two disconnected vertices.
    h0, h1, _ = compute_exact_flag_intervals(2, [])
    assert_intervals(h0, [(0.0, 1.0), (0.0, 1.0)])
    assert_intervals(h1, [])

    # 3. One edge.
    h0, h1, _ = compute_exact_flag_intervals(2, [(0, 1, 0.3)])
    assert_intervals(h0, [(0.0, 0.3), (0.0, 1.0)])
    assert_intervals(h1, [])

    # 4. Triangle: the cycle is born and killed at the final edge/triangle time.
    h0, h1, triangles = compute_exact_flag_intervals(
        3, [(0, 1, 0.2), (1, 2, 0.4), (0, 2, 0.7)]
    )
    assert triangles == 1
    assert_intervals(h0, [(0.0, 0.2), (0.0, 0.4), (0.0, 1.0)])
    assert_intervals(h1, [(0.7, 0.7)])

    # 5. Square without diagonal: one essential H1 class.
    h0, h1, triangles = compute_exact_flag_intervals(
        4, [(0, 1, 0.1), (1, 2, 0.2), (2, 3, 0.3), (0, 3, 0.5)]
    )
    assert triangles == 0
    assert_intervals(
        h0, [(0.0, 0.1), (0.0, 0.2), (0.0, 0.3), (0.0, 1.0)]
    )
    assert_intervals(h1, [(0.5, 1.0)])

    # 6. Square plus late diagonal: the old loop dies when the diagonal arrives.
    h0, h1, triangles = compute_exact_flag_intervals(
        4,
        [
            (0, 1, 0.1),
            (1, 2, 0.2),
            (2, 3, 0.3),
            (0, 3, 0.5),
            (0, 2, 0.8),
        ],
    )
    assert triangles == 2
    assert_intervals(
        h0, [(0.0, 0.1), (0.0, 0.2), (0.0, 0.3), (0.0, 1.0)]
    )
    assert_intervals(h1, [(0.5, 0.8), (0.8, 0.8)])

    # 7. Two triangles sharing an edge, including tied filtration values.
    h0, h1, triangles = compute_exact_flag_intervals(
        4,
        [
            (0, 1, 0.2),
            (0, 2, 0.4),
            (1, 2, 0.4),
            (0, 3, 0.4),
            (1, 3, 0.6),
        ],
    )
    assert triangles == 2
    assert_intervals(
        h0, [(0.0, 0.2), (0.0, 0.4), (0.0, 0.4), (0.0, 1.0)]
    )
    assert_intervals(h1, [(0.4, 0.4), (0.6, 0.6)])

    # 8. Disconnected triangle and square.
    h0, h1, triangles = compute_exact_flag_intervals(
        7,
        [
            (0, 1, 0.1),
            (1, 2, 0.2),
            (0, 2, 0.3),
            (3, 4, 0.2),
            (4, 5, 0.3),
            (5, 6, 0.4),
            (3, 6, 0.6),
        ],
    )
    assert triangles == 1
    assert_intervals(
        h0,
        [
            (0.0, 0.1),
            (0.0, 0.2),
            (0.0, 0.2),
            (0.0, 0.3),
            (0.0, 0.4),
            (0.0, 1.0),
            (0.0, 1.0),
        ],
    )
    assert_intervals(h1, [(0.3, 0.3), (0.6, 1.0)])

    # Additional regression: a triangle whose edges enter in a different
    # order from lexicographic order, guarding against raw-edge pivot errors.
    h0, h1, triangles = compute_exact_flag_intervals(
        4,
        [
            (0, 1, 0.7),
            (0, 2, 0.1),
            (1, 2, 0.2),
            (1, 3, 0.3),
            (2, 3, 0.4),
        ],
    )
    assert triangles == 2
    assert len(h0) == 4
    assert len(h1) == 2

    empty_vec = vectorize_flag_persistence(2, [])
    assert empty_vec.shape == (28,)
    assert np.allclose(empty_vec[16:20], [0.0, 0.0, 1.0, 1.0])
    assert np.allclose(empty_vec[:8], [0, 0, 0, 0, 0, 0, 0, 1])

    print("All synthetic exact H0/H1 persistence tests PASSED.\n")


def _get_tensor_array(data, key):
    if key not in data:
        raise KeyError(f"Required M1 artifact field missing: {key}")
    value = data[key]
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _build_timestamp_groups(timestamps, num_edges):
    timestamps = np.asarray(timestamps).reshape(-1)
    if len(timestamps) != num_edges:
        raise ValueError(
            f"Timestamp count {len(timestamps)} does not match edge count {num_edges}"
        )
    if num_edges == 0:
        return []

    if np.any(timestamps[1:] < timestamps[:-1]):
        raise ValueError("M1 events are not sorted by non-decreasing timestamp")

    groups = []
    start = 0
    while start < num_edges:
        end = start + 1
        while end < num_edges and timestamps[end] == timestamps[start]:
            end += 1
        groups.append((timestamps[start].item(), start, end))
        start = end
    return groups


def compute_pair_tda_features(adj_out, adj_in, u: int, v: int):
    """
    66-dim descriptor:
      28 positive signed-view flag persistence features,
      28 negative signed-view flag persistence features,
      10 local directed/reciprocal causal statistics.

    The persistence complexes are undirected within each sign view. Direction
    is represented separately by the 10 local causal statistics.
    """
    num_v, sub_edges = extract_2hop_causal_subgraph(adj_out, adj_in, u, v)

    positive_pair_filtration = {}
    negative_pair_filtration = {}
    positive_count = negative_count = 0
    positive_sum = negative_sum = 0.0

    for a, b, weight in sub_edges:
        if a == b:
            continue
        pair = (min(a, b), max(a, b))
        weight_norm = float(weight) / 10.0

        if weight_norm > 0:
            positive_count += 1
            positive_sum += weight_norm
            filtration = 1.0 - weight_norm
            if pair not in positive_pair_filtration:
                positive_pair_filtration[pair] = filtration
            else:
                positive_pair_filtration[pair] = min(
                    positive_pair_filtration[pair], filtration
                )
        elif weight_norm < 0:
            negative_count += 1
            negative_sum += abs(weight_norm)
            filtration = 1.0 - abs(weight_norm)
            if pair not in negative_pair_filtration:
                negative_pair_filtration[pair] = filtration
            else:
                negative_pair_filtration[pair] = min(
                    negative_pair_filtration[pair], filtration
                )

    positive_edges = [
        (a, b, filtration)
        for (a, b), filtration in positive_pair_filtration.items()
    ]
    negative_edges = [
        (a, b, filtration)
        for (a, b), filtration in negative_pair_filtration.items()
    ]

    phi_positive = vectorize_flag_persistence(num_v, positive_edges)
    phi_negative = vectorize_flag_persistence(num_v, negative_edges)

    reverse_weight = float(adj_out[v].get(u, 0.0)) / 10.0
    has_reverse = 1.0 if reverse_weight != 0.0 else 0.0

    u_out_positive = sum(1 for weight in adj_out[u].values() if weight > 0)
    u_out_negative = sum(1 for weight in adj_out[u].values() if weight < 0)
    v_in_positive = sum(1 for weight in adj_in[v].values() if weight > 0)
    v_in_negative = sum(1 for weight in adj_in[v].values() if weight < 0)

    denominator = max(1.0, float(len(sub_edges)))
    local_directional_stats = np.asarray(
        [
            np.log1p(num_v) / 5.0,
            np.log1p(len(sub_edges)) / 6.0,
            positive_count / denominator,
            negative_count / denominator,
            (positive_sum - negative_sum) / denominator,
            reverse_weight,
            has_reverse,
            u_out_negative / max(1.0, float(u_out_positive + u_out_negative)),
            v_in_negative / max(1.0, float(v_in_positive + v_in_negative)),
            np.log1p(v_in_positive + v_in_negative) / 5.0,
        ],
        dtype=np.float32,
    )

    features = np.concatenate(
        [phi_positive, phi_negative, local_directional_stats], axis=0
    )
    if features.shape != (66,):
        raise RuntimeError(f"Expected 66 features, got {features.shape}")
    return features


def extract_m3_exact(dataset_name: str):
    start_time = time.time()
    m1_path = os.path.join(DATA_DIR, f"{dataset_name}_m1_splits.pt")
    if not os.path.exists(m1_path):
        raise FileNotFoundError(f"M1 artifact not found: {m1_path}")

    data = torch.load(m1_path, map_location="cpu", weights_only=False)
    num_nodes = int(data["num_nodes"])
    edge_index = _get_tensor_array(data, "edge_index").astype(np.int64)
    edge_weight = _get_tensor_array(data, "edge_weight").astype(np.float32)
    timestamps = _get_tensor_array(data, "timestamps")
    num_edges = edge_index.shape[1]

    if edge_index.shape[0] != 2:
        raise ValueError(f"edge_index must have shape [2,E], got {edge_index.shape}")
    if len(edge_weight) != num_edges:
        raise ValueError("edge_weight count does not match edge_index")
    if np.any(edge_index < 0) or np.any(edge_index >= num_nodes):
        raise ValueError("M1 edge_index contains node IDs outside [0,num_nodes)")

    timestamp_groups = _build_timestamp_groups(timestamps, num_edges)

    # If M1 saved timestamp groups, verify that they match the groups rebuilt
    # from the authoritative event timestamps.
    if "ts_groups" in data:
        saved_groups = data["ts_groups"]
        saved_count = len(saved_groups)
        if saved_count != len(timestamp_groups):
            raise ValueError(
                "Saved ts_groups count does not match groups rebuilt from timestamps"
            )

    dummy_features = compute_pair_tda_features(
        [{} for _ in range(2)], [{} for _ in range(2)], 0, 1
    )
    tda_dim = int(len(dummy_features))
    if tda_dim != 66:
        raise RuntimeError(f"Expected 66-dimensional features, got {tda_dim}")

    tda_features = np.zeros((num_edges, tda_dim), dtype=np.float32)
    adj_out = [{} for _ in range(num_nodes)]
    adj_in = [{} for _ in range(num_nodes)]

    print("=" * 74)
    print(f"MILESTONE 3.1-3.3: EXACT FLAG PERSISTENT HOMOLOGY ({dataset_name.upper()})")
    print("=" * 74)
    print(
        f"Total Events: {num_edges} | Timestamp Groups: {len(timestamp_groups)} "
        f"| Feature Dim: {tda_dim}"
    )

    for group_index, (_, start_index, end_index) in enumerate(timestamp_groups):
        # First compute every event in this timestamp group from G_<t.
        # No event in a simultaneous timestamp group can leak into another.
        for event_index in range(start_index, end_index):
            source = int(edge_index[0, event_index])
            target = int(edge_index[1, event_index])
            tda_features[event_index] = compute_pair_tda_features(
                adj_out, adj_in, source, target
            )

        # Only after all features for this timestamp are computed do we update
        # the causal history with the complete timestamp group.
        for event_index in range(start_index, end_index):
            source = int(edge_index[0, event_index])
            target = int(edge_index[1, event_index])
            weight = float(edge_weight[event_index])
            adj_out[source][target] = weight
            adj_in[target][source] = weight

        if (
            (group_index + 1) % 1000 == 0
            or (group_index + 1) == len(timestamp_groups)
        ):
            elapsed = time.time() - start_time
            print(
                f"Processed {end_index:5d}/{num_edges} "
                f"({end_index / max(1, num_edges) * 100:5.1f}%) | "
                f"Elapsed: {elapsed:5.1f}s"
            )

    if not np.isfinite(tda_features).all():
        raise ValueError("TDA feature matrix contains NaN or Inf")

    val_mask = _get_tensor_array(data, "val_mask").astype(bool)
    test_mask = _get_tensor_array(data, "test_mask").astype(bool)
    if len(val_mask) != num_edges or len(test_mask) != num_edges:
        raise ValueError("Validation/test masks must have one entry per event")

    view_dim = 28
    pos_h1_count_index = 16 + 4
    pos_h1_essential_index = 16 + 5
    pos_h1_mean_index = 16 + 6
    neg_h1_count_index = view_dim + 16 + 4
    neg_h1_essential_index = view_dim + 16 + 5
    neg_h1_mean_index = view_dim + 16 + 6

    print("-" * 74)
    print("M3.3 EXACT TOPOLOGICAL VALIDATION AUDIT (66-DIM)")
    print("-" * 74)

    if val_mask.any():
        print(
            "VAL  Zero-Cycle Ratio -> "
            f"PosView: {(tda_features[val_mask, pos_h1_count_index] == 0).mean():.4f} | "
            f"NegView: {(tda_features[val_mask, neg_h1_count_index] == 0).mean():.4f}"
        )
        print(
            "VAL  Exact H1 Mean Life -> "
            f"PosView: {tda_features[val_mask, pos_h1_mean_index].mean():.4f} | "
            f"NegView: {tda_features[val_mask, neg_h1_mean_index].mean():.4f}"
        )

    if test_mask.any():
        print(
            "TEST Zero-Cycle Ratio -> "
            f"PosView: {(tda_features[test_mask, pos_h1_count_index] == 0).mean():.4f} | "
            f"NegView: {(tda_features[test_mask, neg_h1_count_index] == 0).mean():.4f}"
        )
        print(
            "TEST Exact H1 Mean Life -> "
            f"PosView: {tda_features[test_mask, pos_h1_mean_index].mean():.4f} | "
            f"NegView: {tda_features[test_mask, neg_h1_mean_index].mean():.4f}"
        )
        print(
            "TEST Unclosed H1 Ratio/V -> "
            f"PosView: {tda_features[test_mask, pos_h1_essential_index].mean():.4f} | "
            f"NegView: {tda_features[test_mask, neg_h1_essential_index].mean():.4f}"
        )

    print(
        f"Non-zero Ratio: {np.count_nonzero(tda_features) / max(1, tda_features.size):.4f} | "
        f"Range: [{tda_features.min():.4f}, {tda_features.max():.4f}]"
    )

    provisional_path = os.path.join(DATA_DIR, f"{dataset_name}_m3_tda.pt")
    if os.path.exists(provisional_path):
        provisional = torch.load(
            provisional_path, map_location="cpu", weights_only=False
        )["tda_features"].cpu().numpy()
        print(
            "[Comparison only; not used] "
            f"Provisional shape={provisional.shape} | Exact shape={tda_features.shape}"
        )

    output_path = os.path.join(DATA_DIR, f"{dataset_name}_m3_exact_tda.pt")
    artifact = {
        "dataset": dataset_name,
        "tda_features": torch.tensor(tda_features, dtype=torch.float32),
        "tda_dim": tda_dim,
        "num_bins": NUM_BINS,
        "max_subgraph_nodes": MAX_SUBGRAPH_NODES,
        "filtration_horizon": FILTRATION_HORIZON,
        "method": "full_z2_boundary_reduction_flag_2skeleton_horizon_capped",
        "directionality_note": (
            "Persistence is computed on separate undirected positive/negative "
            "views; direction is represented by local causal statistics."
        ),
    }
    torch.save(artifact, output_path)

    print(f"Saved exact 66-dim M3 artifact -> {output_path}")
    print(f"Total elapsed: {time.time() - start_time:.1f}s")
    print("=" * 74 + "\n")


if __name__ == "__main__":
    run_synthetic_tda_tests()
    for dataset in ("bitcoinalpha", "bitcoinotc"):
        extract_m3_exact(dataset)
