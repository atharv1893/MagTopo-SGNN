#!/usr/bin/env python3
"""Leakage-controlled M2 magnetic spectral embeddings."""
import os, hashlib, random
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh
import torch

DATA_DIR = "./data_processed"
DATASETS = ["bitcoinalpha", "bitcoinotc"]
Q_VALUES = [0.05, 0.15, 0.25]
NUM_EIGENVECTORS = 16
SPEC_CONTEXT_FRAC = 0.50


def as_numpy(x, dtype=None):
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=dtype)


def edge_hash(edge_index):
    return hashlib.sha256(np.ascontiguousarray(edge_index).tobytes()).hexdigest()


def build_magnetic_signed_laplacian(edge_index, edge_weight, num_nodes, q):
    """
    Hermitian signed magnetic Laplacian.

    Polarity = sign(W + W.T), while direction phase is determined by
    (W - W.T) / (|W| + |W.T|). Exact reciprocal polarity cancellation
    is assigned zero adjacency (not an arbitrary positive polarity).
    Degree is computed from |H| after this cancellation.
    """
    if edge_index.shape[0] != 2 or edge_weight.shape[0] != edge_index.shape[1]:
        raise ValueError("Expected edge_index [2,E] and edge_weight [E].")
    src, dst = edge_index.astype(np.int64, copy=False)
    w = edge_weight.astype(np.float64, copy=False) / 10.0
    W = sp.coo_matrix((w, (src, dst)), shape=(num_nodes, num_nodes)).tocsr()
    W.sum_duplicates()
    WT = W.T.tocsr()
    Aabs = ((abs(W) + abs(WT)) * 0.5).tocsr()
    Wsum, Wdiff = (W + WT).tocsr(), (W - WT).tocsr()
    Wden = (abs(W) + abs(WT)).tocsr()

    coo = Aabs.tocoo()
    h = np.zeros(coo.nnz, dtype=np.complex128)
    for k, (r, c, mag) in enumerate(zip(coo.row, coo.col, coo.data)):
        s = float(Wsum[r, c])
        d = float(Wdiff[r, c])
        den = float(Wden[r, c])
        theta = d / den if den > 0 else 0.0
        polarity = 1.0 if s > 0 else (-1.0 if s < 0 else 0.0)
        h[k] = polarity * float(mag) * np.exp(2j * np.pi * q * theta)

    H = sp.coo_matrix((h, (coo.row, coo.col)),
                      shape=(num_nodes, num_nodes), dtype=np.complex128).tocsr()
    H.eliminate_zeros()
    degree = np.asarray(abs(H).sum(axis=1)).ravel()
    invsqrt = np.zeros_like(degree)
    nz = degree > 0
    invsqrt[nz] = 1.0 / np.sqrt(degree[nz])
    D = sp.diags(invsqrt, format="csr")
    L = (sp.eye(num_nodes, dtype=np.complex128, format="csr") - D @ H @ D).tocsr()
    herr = float(sp.linalg.norm(L - L.getH()))
    if herr >= 1e-10:
        raise AssertionError(f"Non-Hermitian Laplacian: {herr:.3e}")
    return L, herr


def extract_causal_m2(dataset):
    path = os.path.join(DATA_DIR, f"{dataset}_m1_splits.pt")
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    m1 = torch.load(path, map_location="cpu", weights_only=False)
    required = ["edge_index", "edge_weight", "timestamps", "train_mask",
                "val_mask", "test_mask", "num_nodes"]
    missing = [k for k in required if k not in m1]
    if missing:
        raise KeyError(f"M1 artifact missing: {missing}")

    n = int(m1["num_nodes"])
    ei = as_numpy(m1["edge_index"], np.int64)
    ew = as_numpy(m1["edge_weight"], np.float64)
    ts = as_numpy(m1["timestamps"])
    tr = as_numpy(m1["train_mask"], bool)
    va = as_numpy(m1["val_mask"], bool)
    te = as_numpy(m1["test_mask"], bool)
    E = ei.shape[1]
    if ei.shape != (2, E) or len(ew) != E or len(ts) != E or len(tr) != E:
        raise ValueError("M1 event arrays have inconsistent lengths.")
    if np.any(ts[1:] < ts[:-1]):
        raise ValueError("M1 events must be chronologically sorted.")
    if np.any(tr & va) or np.any(tr & te) or np.any(va & te):
        raise AssertionError("M1 masks overlap.")

    cut_i = min(int(np.floor(SPEC_CONTEXT_FRAC * E)), E - 1)
    t_cut = ts[cut_i]
    context = tr & (ts <= t_cut)
    train_sup = tr & (ts > t_cut)
    if not context.any() or not train_sup.any():
        raise ValueError("Empty spectral context or supervised training mask.")
    if np.any(context & train_sup) or np.any(context & ~tr) or np.any(train_sup & ~tr):
        raise AssertionError("Invalid context/supervised masks.")
    if ts[context].max() >= ts[train_sup].min():
        raise AssertionError("Spectral context must strictly precede supervised train.")

    ctx_ei, ctx_ew = ei[:, context], ew[context]
    active = np.unique(ctx_ei.reshape(-1))
    if len(active) <= NUM_EIGENVECTORS:
        raise ValueError("Too few active context nodes for requested eigenvectors.")
    g2a = np.full(n, -1, dtype=np.int64)
    g2a[active] = np.arange(len(active))
    local_ei = np.vstack((g2a[ctx_ei[0]], g2a[ctx_ei[1]]))

    print("=" * 76)
    print(f"CAUSAL M2: {dataset.upper()}")
    print(f"All events={E:,} | M1 train={tr.sum():,} | context={context.sum():,} "
          f"| supervised train={train_sup.sum():,} | val={va.sum():,} | test={te.sum():,}")
    print(f"Cutoff={t_cut} | active context nodes={len(active):,}/{n:,}")
    print(f"Context/all={context.sum()/E:.4f} | supervised/all={train_sup.sum()/E:.4f}")

    embeddings, eigenvalues, joint_parts = {}, {}, []
    for q in Q_VALUES:
        L, herr = build_magnetic_signed_laplacian(local_ei, ctx_ew, len(active), q)
        vals, vecs = eigsh(L, k=NUM_EIGENVECTORS, sigma=-1e-5,
                           which="LM", tol=1e-8,
                           maxiter=max(1000, 20 * len(active)))
        order = np.argsort(vals.real)
        vals, vecs = vals.real[order], vecs[:, order]

        # eigsh eigenvectors are already orthonormal. Do not QR: QR can
        # mix vectors from different eigenvalues and destroy eigenvector status.
        for j in range(NUM_EIGENVECTORS):
            i = int(np.argmax(np.abs(vecs[:, j])))
            a = abs(vecs[i, j])
            if a > 1e-12:
                vecs[:, j] *= np.conj(vecs[i, j]) / a

        ortho = float(np.linalg.norm(vecs.conj().T @ vecs - np.eye(NUM_EIGENVECTORS)))
        residual = float(np.linalg.norm(L @ vecs - vecs * vals[None, :]) /
                         max(1.0, np.linalg.norm(vecs)))
        if ortho >= 1e-7 or residual >= 1e-6:
            raise AssertionError(f"Eigenpair check failed q={q}: ortho={ortho}, residual={residual}")

        full = np.zeros((n, 2 * NUM_EIGENVECTORS), dtype=np.float32)
        full[active, :NUM_EIGENVECTORS] = vecs.real.astype(np.float32)
        full[active, NUM_EIGENVECTORS:] = vecs.imag.astype(np.float32)
        key = f"q_{q:.2f}"
        embeddings[key] = torch.from_numpy(full.copy())
        eigenvalues[key] = torch.from_numpy(vals.astype(np.float32))
        joint_parts.append(full)
        print(f"q={q:.2f} | Herm={herr:.2e} | Ortho={ortho:.2e} "
              f"| EigResidual={residual:.2e} | selected eig range=[{vals[0]:.5f},{vals[-1]:.5f}]")

    active_flag = np.zeros((n, 1), dtype=np.float32)
    active_flag[active, 0] = 1.0
    joint = np.hstack(joint_parts + [active_flag]).astype(np.float32)
    if joint.shape != (n, 97) or not np.isfinite(joint).all():
        raise AssertionError(f"Invalid joint embedding: {joint.shape}")

    out = os.path.join(DATA_DIR, f"{dataset}_m2_causal_magnetic.pt")
    torch.save({
        "dataset": dataset,
        "q_values": list(Q_VALUES),
        "num_eigenvectors": NUM_EIGENVECTORS,
        "num_nodes": n,
        "num_events": E,
        "spec_context_frac_global": SPEC_CONTEXT_FRAC,
        "t_spec_cut": t_cut.item() if hasattr(t_cut, "item") else t_cut,
        "spec_context_mask": torch.from_numpy(context.copy()),
        "train_sup_mask": torch.from_numpy(train_sup.copy()),
        "is_spec_active": torch.from_numpy(active_flag[:, 0].astype(bool)),
        "per_q_embeddings": embeddings,
        "per_q_eigenvalues": eigenvalues,
        "joint_embedding": torch.from_numpy(joint),
        "edge_index_sha256": hashlib.sha256(np.ascontiguousarray(ei).tobytes()).hexdigest(),
        "polarity_tie_policy": "exact_symmetric_cancellation_is_dropped",
    }, out)
    print(f"Saved {out} | joint shape={joint.shape}\n")


if __name__ == "__main__":
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    os.makedirs(DATA_DIR, exist_ok=True)
    for name in DATASETS:
        extract_causal_m2(name)
