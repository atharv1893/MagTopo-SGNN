import os
import csv
from datetime import datetime, timezone
from collections import Counter, defaultdict
import numpy as np
import torch

DATA_DIR = "./data_processed"
DB_DIR = "./db"


def find_local_datasets() -> list[tuple[str, str]]:
    if not os.path.isdir(DB_DIR):
        return []

    datasets = []
    for filename in sorted(os.listdir(DB_DIR)):
        if filename.startswith("soc-sign-") and filename.endswith(".csv"):
            name = filename[len("soc-sign-"):-len(".csv")]
            datasets.append((name, os.path.join(DB_DIR, filename)))
    return datasets


def fmt_ts(ts: int) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def audit_and_process(name: str, csv_path: str):

    raw_rows = []
    self_loops = 0
    zero_ratings = 0

    with open(csv_path, "rt", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row or row[0].startswith("#"):
                continue
            u = int(float(row[0]))
            v = int(float(row[1]))
            rating = float(row[2])
            ts = int(round(float(row[3])))  # OTC contains float timestamps

            if u == v:
                self_loops += 1
                continue
            if rating == 0.0:
                zero_ratings += 1
                continue
            raw_rows.append((ts, u, v, rating))

    # Deterministic chronological sort: (timestamp, src, dst, rating)
    raw_rows.sort(key=lambda x: (x[0], x[1], x[2], x[3]))

    # Contiguous node mapping (0 ... N-1)
    unique_nodes = sorted({r[1] for r in raw_rows} | {r[2] for r in raw_rows})
    node_to_idx = {orig: idx for idx, orig in enumerate(unique_nodes)}
    num_nodes = len(unique_nodes)

    timestamps = np.array([r[0] for r in raw_rows], dtype=np.int64)
    src = np.array([node_to_idx[r[1]] for r in raw_rows], dtype=np.int64)
    dst = np.array([node_to_idx[r[2]] for r in raw_rows], dtype=np.int64)
    ratings = np.array([r[3] for r in raw_rows], dtype=np.float32)
    labels = (ratings > 0).astype(np.int64)  # 1 = Positive, 0 = Negative

    # Exact duplicate events vs. repeated (u->v) ratings over time
    exact_event_counts = Counter(zip(src.tolist(), dst.tolist(), timestamps.tolist()))
    exact_same_ts_dups = sum(c - 1 for c in exact_event_counts.values() if c > 1)

    pair_history = defaultdict(list)
    for idx in range(len(raw_rows)):
        pair_history[(int(src[idx]), int(dst[idx]))].append((int(timestamps[idx]), float(ratings[idx])))

    repeated_pairs = {p: hist for p, hist in pair_history.items() if len(hist) > 1}
    total_repeated_events = sum(len(h) - 1 for h in repeated_pairs.values())
    sign_flip_pairs = sum(
        1 for h in repeated_pairs.values()
        if len({1 if r > 0 else -1 for _, r in h}) > 1
    )

    # Reciprocal relationship audit
    directed_pairs = set(pair_history.keys())
    reciprocal_unordered = sum(1 for (u, v) in directed_pairs if (v, u) in directed_pairs) // 2
    same_ts_reciprocal = 0
    for (u, v) in directed_pairs:
        if u < v and (v, u) in directed_pairs:
            ts_uv = {t for t, _ in pair_history[(u, v)]}
            ts_vu = {t for t, _ in pair_history[(v, u)]}
            if ts_uv & ts_vu:
                same_ts_reciprocal += 1

    # Strict timestamp-boundary chronological split (70% / 15% / 15%)
    n_total = len(raw_rows)
    t_train_cut = timestamps[int(0.70 * n_total)]
    t_val_cut = timestamps[int(0.85 * n_total)]

    train_mask = timestamps <= t_train_cut
    val_mask = (timestamps > t_train_cut) & (timestamps <= t_val_cut)
    test_mask = timestamps > t_val_cut

    # Verify zero timestamp leakage
    assert timestamps[train_mask].max() < timestamps[val_mask].min()
    assert timestamps[val_mask].max() < timestamps[test_mask].min()

    # Cold-start node & repeated pair across split audit
    train_nodes = set(src[train_mask]).union(set(dst[train_mask]))
    val_nodes = set(src[val_mask]).union(set(dst[val_mask]))
    test_nodes = set(src[test_mask]).union(set(dst[test_mask]))

    print("\n" + "=" * 72)
    print(f"MILESTONE 1 AUDIT REPORT: {name.upper()}")
    print("=" * 72)
    print(f"Nodes: {num_nodes} | Valid Directed Events: {n_total} | Self-loops removed: {self_loops} | Zero-ratings: {zero_ratings}")
    print(f"Temporal Span: {fmt_ts(int(timestamps.min()))}  -->  {fmt_ts(int(timestamps.max()))}")
    print(f"Unique Timestamps: {len(np.unique(timestamps))} | Same-TS identical (u,v,t) duplicates: {exact_same_ts_dups}")
    print(f"Repeated (u->v) pairs: {len(repeated_pairs)} ({total_repeated_events} extra events; {sign_flip_pairs} pairs flipped sign)")
    print(f"Reciprocal (u<->v) pairs: {reciprocal_unordered} (with identical timestamp overlap: {same_ts_reciprocal})")
    print("-" * 72)

    for split_name, mask in [("TRAIN", train_mask), ("VAL", val_mask), ("TEST", test_mask)]:
        cnt = int(mask.sum())
        pos = int((labels[mask] == 1).sum())
        neg = int((labels[mask] == 0).sum())
        mean_r = float(ratings[mask].mean())
        print(
            f"{split_name:5s} | N={cnt:5d} ({cnt/n_total*100:5.1f}%) | "
            f"Pos={pos:5d} ({pos/cnt*100:5.1f}%) | Neg={neg:4d} ({neg/cnt*100:4.1f}%) | "
            f"MeanRating={mean_r:+.2f}"
        )

    print("-" * 72)
    print(f"Cold-start nodes (unseen in TRAIN) -> VAL: {len(val_nodes - train_nodes)} | TEST: {len(test_nodes - train_nodes)}")
    print("Rating value histogram:", dict(sorted(Counter(ratings.astype(int).tolist()).items())))
    print("=" * 72)

    out_path = os.path.join(DATA_DIR, f"{name}_m1_splits.pt")
    torch.save(
        {
            "dataset": name,
            "num_nodes": num_nodes,
            "node_to_idx": node_to_idx,
            "edge_index": torch.tensor(np.vstack([src, dst]), dtype=torch.long),
            "edge_weight": torch.tensor(ratings, dtype=torch.float32),
            "timestamps": torch.tensor(timestamps, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "train_mask": torch.tensor(train_mask, dtype=torch.bool),
            "val_mask": torch.tensor(val_mask, dtype=torch.bool),
            "test_mask": torch.tensor(test_mask, dtype=torch.bool),
            "t_train_cut": int(t_train_cut),
            "t_val_cut": int(t_val_cut),
        },
        out_path,
    )
    print(f"Saved frozen artifact -> {out_path}")


if __name__ == "__main__":
    datasets = find_local_datasets()
    if not datasets:
        raise SystemExit(f"No local CSV datasets found in {DB_DIR}")

    for ds_name, csv_path in datasets:
        audit_and_process(ds_name, csv_path)
