
import os
import time
import numpy as np
import torch
from collections import defaultdict


# ============================================================
# CONFIGURATION
# ============================================================

DATA_DIR = "./data_processed"
NUM_BINS = 8
MAX_SUBGRAPH_NODES = 120


# ============================================================
# 1. CAUSAL 2-HOP SUBGRAPH EXTRACTION
# ============================================================

def extract_2hop_causal_subgraph(
    adj_out,
    adj_in,
    u: int,
    v: int,
    max_nodes: int = MAX_SUBGRAPH_NODES
):

    nodes = {u, v}

    # 1-hop neighbors of u and v
    hop1_scores = defaultdict(float)

    for target in (u, v):

        for nbr, w in adj_out[target].items():
            hop1_scores[nbr] = max(
                hop1_scores[nbr],
                abs(w)
            )

        for nbr, w in adj_in[target].items():
            hop1_scores[nbr] = max(
                hop1_scores[nbr],
                abs(w)
            )

    hop1_sorted = sorted(
        hop1_scores.keys(),
        key=lambda x: (-hop1_scores[x], x)
    )

    for nbr in hop1_sorted:

        if len(nodes) >= max_nodes:
            break

        nodes.add(nbr)

    # 2-hop neighbors
    if len(nodes) < max_nodes:

        hop2_scores = defaultdict(float)

        for mid in list(nodes):

            for nbr, w in adj_out[mid].items():

                if nbr not in nodes:
                    hop2_scores[nbr] = max(
                        hop2_scores[nbr],
                        abs(w)
                    )

            for nbr, w in adj_in[mid].items():

                if nbr not in nodes:
                    hop2_scores[nbr] = max(
                        hop2_scores[nbr],
                        abs(w)
                    )

        hop2_sorted = sorted(
            hop2_scores.keys(),
            key=lambda x: (-hop2_scores[x], x)
        )

        for nbr in hop2_sorted:

            if len(nodes) >= max_nodes:
                break

            nodes.add(nbr)

    sub_nodes = sorted(nodes)

    local_map = {
        g: i for i, g in enumerate(sub_nodes)
    }

    # Collect all induced directed edges
    sub_edges = []

    for a in sub_nodes:

        la = local_map[a]

        for b, w in adj_out[a].items():

            if b in local_map:
                sub_edges.append(
                    (la, local_map[b], w)
                )

    return len(sub_nodes), sub_edges


# ============================================================
# 2. PERSISTENCE FEATURES FOR ONE SIGNED VIEW
# ============================================================

def compute_view_persistence(
    num_v: int,
    undirected_filt_edges: list,
    num_bins: int = NUM_BINS
):
    """
    Computes:
      - H0 persistence lifetimes using Union-Find / Kruskal
      - Approximate H1 cycle lifetimes using triangle closure

    Edges:
        (a, b, filtration_value)

    Filtration values lie in [0, 1).

    Output dimension:
        2 * num_bins + 10
    """

    if num_v == 0 or not undirected_filt_edges:

        return np.zeros(
            2 * num_bins + 10,
            dtype=np.float32
        )

    # Sort edges by filtration birth time
    edges_sorted = sorted(
        undirected_filt_edges,
        key=lambda x: (x[2], x[0], x[1])
    )

    # --------------------------------------------------------
    # H0: Union-Find / Kruskal
    # --------------------------------------------------------

    parent = list(range(num_v))

    def find(x):

        while parent[x] != x:

            parent[x] = parent[parent[x]]
            x = parent[x]

        return x

    h0_lifetimes = []
    cycle_edges = []

    adj_f = defaultdict(dict)

    for a, b, f_val in edges_sorted:

        adj_f[a][b] = f_val
        adj_f[b][a] = f_val

        ra = find(a)
        rb = find(b)

        if ra != rb:

            parent[ra] = rb

            # Components are born at 0.0
            h0_lifetimes.append(f_val)

        else:

            cycle_edges.append(
                (a, b, f_val)
            )

    num_components = len({
        find(i) for i in range(num_v)
    })

    # --------------------------------------------------------
    # H1: Triangle-closing approximation
    # --------------------------------------------------------

    h1_births = []
    h1_lifetimes = []

    for a, b, b1 in cycle_edges:

        common = (
            set(adj_f[a].keys())
            &
            set(adj_f[b].keys())
        )

        if common:

            d1 = min(
                max(
                    b1,
                    adj_f[a][c],
                    adj_f[b][c]
                )
                for c in common
            )

        else:

            d1 = 1.0

        l1 = max(0.0, d1 - b1)

        h1_births.append(b1)
        h1_lifetimes.append(l1)

    # --------------------------------------------------------
    # Vectorize persistence information
    # --------------------------------------------------------

    h0_arr = (
        np.array(h0_lifetimes, dtype=np.float32)
        if h0_lifetimes
        else np.zeros(0, dtype=np.float32)
    )

    h1_arr = (
        np.array(h1_lifetimes, dtype=np.float32)
        if h1_lifetimes
        else np.zeros(0, dtype=np.float32)
    )

    b1_arr = (
        np.array(h1_births, dtype=np.float32)
        if h1_births
        else np.zeros(0, dtype=np.float32)
    )

    # Histograms
    h0_hist, _ = np.histogram(
        h0_arr,
        bins=num_bins,
        range=(0.0, 1.0)
    )

    h1_hist, _ = np.histogram(
        h1_arr,
        bins=num_bins,
        range=(0.0, 1.0)
    )

    scale = float(max(1, num_v))

    h0_hist = (
        h0_hist / scale
    ).astype(np.float32)

    h1_hist = (
        h1_hist / scale
    ).astype(np.float32)

    # Persistence entropy
    if h1_arr.sum() > 1e-12:

        p = h1_arr / h1_arr.sum()
        p = p[p > 0]

        h1_entropy = float(
            -np.sum(p * np.log(p + 1e-12))
        )

    else:

        h1_entropy = 0.0

    # Statistical descriptors
    stats = np.array(
        [
            len(h0_arr) / scale,
            float(h0_arr.mean()) if len(h0_arr) else 0.0,
            float(h0_arr.max()) if len(h0_arr) else 0.0,
            num_components / scale,

            len(h1_arr) / scale,
            float(h1_arr.mean()) if len(h1_arr) else 0.0,
            float(h1_arr.max()) if len(h1_arr) else 0.0,
            float(h1_arr.sum()) / scale,

            float(b1_arr.mean()) if len(b1_arr) else 0.0,
            h1_entropy,
        ],
        dtype=np.float32
    )

    return np.concatenate(
        [h0_hist, h1_hist, stats],
        axis=0
    )


# ============================================================
# 3. PAIRWISE SIGNED-DIRECTED TDA FEATURES
# ============================================================

def compute_pair_tda_features(
    adj_out,
    adj_in,
    u: int,
    v: int
):
    """
    Computes dual positive-trust and negative-distrust
    persistence features and local signed-directed summaries.
    """

    num_v, sub_edges = extract_2hop_causal_subgraph(
        adj_out,
        adj_in,
        u,
        v
    )

    pos_pair_filt = {}
    neg_pair_filt = {}

    pos_cnt = 0
    neg_cnt = 0

    pos_sum = 0.0
    neg_sum = 0.0

    for a, b, w in sub_edges:

        if a == b:
            continue

        p_min, p_max = (
            (a, b) if a < b else (b, a)
        )

        w_norm = w / 10.0

        if w_norm > 0:

            pos_cnt += 1
            pos_sum += w_norm

            f_val = 1.0 - w_norm

            if (
                (p_min, p_max) not in pos_pair_filt
                or
                f_val < pos_pair_filt[(p_min, p_max)]
            ):

                pos_pair_filt[
                    (p_min, p_max)
                ] = f_val

        elif w_norm < 0:

            neg_cnt += 1
            neg_sum += abs(w_norm)

            f_val = 1.0 - abs(w_norm)

            if (
                (p_min, p_max) not in neg_pair_filt
                or
                f_val < neg_pair_filt[(p_min, p_max)]
            ):

                neg_pair_filt[
                    (p_min, p_max)
                ] = f_val

    pos_edges = [
        (a, b, f)
        for (a, b), f in pos_pair_filt.items()
    ]

    neg_edges = [
        (a, b, f)
        for (a, b), f in neg_pair_filt.items()
    ]

    # Separate positive and negative persistence views
    phi_pos = compute_view_persistence(
        num_v,
        pos_edges
    )

    phi_neg = compute_view_persistence(
        num_v,
        neg_edges
    )

    # --------------------------------------------------------
    # Local causal endpoint and reciprocity indicators
    # --------------------------------------------------------

    rev_uv = adj_out[v].get(u, 0.0) / 10.0

    has_rev = (
        1.0 if rev_uv != 0.0 else 0.0
    )

    u_out_pos = sum(
        1 for w in adj_out[u].values()
        if w > 0
    )

    u_out_neg = sum(
        1 for w in adj_out[u].values()
        if w < 0
    )

    v_in_pos = sum(
        1 for w in adj_in[v].values()
        if w > 0
    )

    v_in_neg = sum(
        1 for w in adj_in[v].values()
        if w < 0
    )

    local_dir_stats = np.array(
        [
            np.log1p(num_v) / 5.0,
            np.log1p(len(sub_edges)) / 6.0,

            pos_cnt / max(
                1.0,
                float(len(sub_edges))
            ),

            neg_cnt / max(
                1.0,
                float(len(sub_edges))
            ),

            (pos_sum - neg_sum) / max(
                1.0,
                float(len(sub_edges))
            ),

            rev_uv,
            has_rev,

            u_out_neg / max(
                1.0,
                float(u_out_pos + u_out_neg)
            ),

            v_in_neg / max(
                1.0,
                float(v_in_pos + v_in_neg)
            ),

            np.log1p(
                v_in_pos + v_in_neg
            ) / 5.0,
        ],
        dtype=np.float32
    )

    return np.concatenate(
        [
            phi_pos,
            phi_neg,
            local_dir_stats
        ],
        axis=0
    )


# ============================================================
# 4. MILESTONE 3 DATASET EXTRACTION
# ============================================================

def extract_m3_dataset(dataset_name: str):

    t0 = time.time()

    m1_path = os.path.join(
        DATA_DIR,
        f"{dataset_name}_m1_splits.pt"
    )

    if not os.path.exists(m1_path):
        raise FileNotFoundError(
            f"M1 artifact not found: {m1_path}"
        )

    data = torch.load(
        m1_path,
        weights_only=False
    )

    num_nodes = int(data["num_nodes"])

    edge_index = data["edge_index"].numpy()
    edge_weight = data["edge_weight"].numpy()

    timestamps = data["timestamps"].numpy()
    if "ts_groups" in data:
        ts_groups = data["ts_groups"]
    else:
        ts_groups = []
        start = 0
        n_ts = len(timestamps)
        while start < n_ts:
            end = start + 1
            while end < n_ts and timestamps[end] == timestamps[start]:
                end += 1
            ts_groups.append((int(timestamps[start]), start, end))
            start = end

    num_edges = edge_index.shape[1]

    if num_edges == 0:
        raise ValueError(
            f"No events found in {dataset_name}"
        )

    # --------------------------------------------------------
    # Determine exact feature dimension
    # --------------------------------------------------------

    dummy_vec = compute_pair_tda_features(
        [{} for _ in range(2)],
        [{} for _ in range(2)],
        0,
        1
    )

    tda_dim = len(dummy_vec)

    tda_features = np.zeros(
        (num_edges, tda_dim),
        dtype=np.float32
    )

    # --------------------------------------------------------
    # Incremental causal adjacency structures
    # --------------------------------------------------------

    adj_out = [
        {} for _ in range(num_nodes)
    ]

    adj_in = [
        {} for _ in range(num_nodes)
    ]

    print("=" * 72)

    print(
        f"MILESTONE 3: CAUSAL 2-HOP PERSISTENT "
        f"HOMOLOGY ({dataset_name.upper()})"
    )

    print("=" * 72)

    print(
        f"Total Events: {num_edges} | "
        f"Timestamp Groups: {len(ts_groups)} | "
        f"TDA Feature Dim: {tda_dim}"
    )

    # --------------------------------------------------------
    # Chronological causal processing
    # --------------------------------------------------------

    for g_idx, (ts_val, start_idx, end_idx) in enumerate(
        ts_groups
    ):

        # STEP 1:
        # Query all events at timestamp ts_val using
        # ONLY historical events with t' < ts_val.

        for e_idx in range(start_idx, end_idx):

            u = int(edge_index[0, e_idx])
            v = int(edge_index[1, e_idx])

            tda_features[e_idx] = compute_pair_tda_features(
                adj_out,
                adj_in,
                u,
                v
            )

        # STEP 2:
        # Add all simultaneous events only after querying
        # every event in the current timestamp group.

        for e_idx in range(start_idx, end_idx):

            u = int(edge_index[0, e_idx])
            v = int(edge_index[1, e_idx])

            w = float(edge_weight[e_idx])

            adj_out[u][v] = w
            adj_in[v][u] = w

        # Progress reporting
        if (
            (g_idx + 1) % 300 == 0
            or
            (g_idx + 1) == len(ts_groups)
        ):

            elapsed = time.time() - t0

            print(
                f"Processed {end_idx:5d}/{num_edges} events "
                f"({end_idx / num_edges * 100:5.1f}%) | "
                f"Elapsed: {elapsed:5.1f}s"
            )

    # ========================================================
    # 5. NUMERICAL VALIDITY AUDIT
    # ========================================================

    assert not np.isnan(tda_features).any(), (
        "NaN values found in TDA features."
    )

    assert not np.isinf(tda_features).any(), (
        "Infinite values found in TDA features."
    )

    # ========================================================
    # 6. VALIDATION AND TEST H1 PERSISTENCE AUDIT
    # ========================================================

    val_mask = data["val_mask"].numpy()
    test_mask = data["test_mask"].numpy()

    view_dim = 2 * NUM_BINS + 10

    pos_h1_mean_idx = 2 * NUM_BINS + 5

    neg_h1_mean_idx = (
        view_dim + 2 * NUM_BINS + 5
    )

    print("-" * 72)

    print("M3 TOPOLOGICAL FEATURE AUDIT")

    print("-" * 72)

    print(
        f"VAL  Mean 1D Cycle Lifetime -> "
        f"PosView: "
        f"{tda_features[val_mask, pos_h1_mean_idx].mean():.4f} | "
        f"NegView: "
        f"{tda_features[val_mask, neg_h1_mean_idx].mean():.4f}"
    )

    print(
        f"TEST Mean 1D Cycle Lifetime -> "
        f"PosView: "
        f"{tda_features[test_mask, pos_h1_mean_idx].mean():.4f} | "
        f"NegView: "
        f"{tda_features[test_mask, neg_h1_mean_idx].mean():.4f}"
    )

    # ========================================================
    # 7. FEATURE DISTRIBUTION AUDIT
    # ========================================================

    print("-" * 72)

    print(
        f"Feature Shape: {tda_features.shape}"
    )

    print(
        f"Feature Dimension: {tda_dim}"
    )

    print(
        f"Non-zero Feature Ratio: "
        f"{np.count_nonzero(tda_features) / tda_features.size:.4f}"
    )

    print(
        f"Maximum Feature Value: "
        f"{tda_features.max():.6f}"
    )

    print(
        f"Minimum Feature Value: "
        f"{tda_features.min():.6f}"
    )

    # ========================================================
    # 8. SAVE M3 ARTIFACT
    # ========================================================

    out_path = os.path.join(
        DATA_DIR,
        f"{dataset_name}_m3_tda.pt"
    )

    torch.save(
        {
            "dataset": dataset_name,

            "tda_features": torch.tensor(
                tda_features,
                dtype=torch.float32
            ),

            "tda_dim": tda_dim,

            "num_bins": NUM_BINS,

            "max_subgraph_nodes": MAX_SUBGRAPH_NODES,
        },
        out_path
    )

    print(
        f"Saved validated M3 TDA artifact -> "
        f"{out_path} "
        f"(Shape: {tda_features.shape})"
    )

    print("=" * 72 + "\n")


# ============================================================
# 9. MAIN
# ============================================================

if __name__ == "__main__":

    for ds in [
        "bitcoinalpha",
        "bitcoinotc"
    ]:

        extract_m3_dataset(ds)
