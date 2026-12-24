#!/usr/bin/env python3
"""
M6: TDA component-level ablations for MagTopo-SGNN.

Runs ten feature-group experiments on Bitcoin Alpha and Bitcoin OTC:
  1. Positive-view PH only
  2. Negative-view PH only
  3. Both PH views, no local directed statistics
  4. Local directed statistics only
  5. H0 only
  6. H1 only
  7. Lifetime descriptors only
  8. Counts and birth descriptors only
  9. Full 66-D TDA only (M5 B_TDA_Only reference)
 10. Full spectral + TDA fusion (M5 C_Full_Fusion reference)

Uses the M5 model architecture and training hyperparameters, five seeds,
train-only TDA standardization, validation-only checkpoint/threshold
selection, and leaves M4/M5 artifacts untouched.

Run from repository root:
    python -u src/m6_tda_ablations.py

Optional:
    python -u src/m6_tda_ablations.py --datasets bitcoinalpha
    python -u src/m6_tda_ablations.py --epochs 120
"""

import argparse
import os
import random
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
    precision_recall_curve,
    roc_auc_score,
)


# ---------------------------------------------------------------------
# Configuration: deliberately aligned with m5_ablation.py
# ---------------------------------------------------------------------
DATA_DIR = "./data_processed"
RESULTS_DIR = "./results"
DATASETS = ["bitcoinalpha", "bitcoinotc"]
SEEDS = [42, 102, 202, 303, 404]

EPOCHS = 120
BATCH_SIZE = 512
HIDDEN_DIM = 128
DROPOUT = 0.3
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-3
REGRESSION_COEFFICIENT = 0.1
GRAD_CLIP_NORM = 2.0
ALPHA_FIXED = 0.3
EARLY_STOPPING_PATIENCE = 20
PLATEAU_PATIENCE = 8


# ---------------------------------------------------------------------
# Verified 66-dimensional M3 feature groups
# ---------------------------------------------------------------------
IDX_POS_VIEW = list(range(0, 28))
IDX_NEG_VIEW = list(range(28, 56))
IDX_LOCAL_DIR = list(range(56, 66))

# H0: H0 histograms + H0 summary statistics, both signed views.
IDX_H0_ALL = (
    list(range(0, 8)) + list(range(16, 20))
    + list(range(28, 36)) + list(range(44, 48))
)

# H1: H1 histograms + H1 summary statistics, both signed views.
IDX_H1_ALL = (
    list(range(8, 16)) + list(range(20, 27))
    + list(range(36, 44)) + list(range(48, 55))
)

# Lifetime descriptors: lifetime histograms and lifetime-based summaries.
# Excludes component/cycle counts, surviving/essential counts, births,
# and triangle counts.
IDX_LIFETIMES = (
    list(range(0, 16)) + [17, 18, 22, 23, 24, 26]
    + list(range(28, 44)) + [45, 46, 50, 51, 52, 54]
)

# Counts / surviving or essential counts / birth-time / triangle summaries.
IDX_COUNTS_BIRTHS = [
    16, 19, 20, 21, 25, 27,
    44, 47, 48, 49, 53, 55,
]

M6_EXPERIMENTS = [
    {"id": "1_PosView_Only", "tda_idx": IDX_POS_VIEW, "use_spec": False},
    {"id": "2_NegView_Only", "tda_idx": IDX_NEG_VIEW, "use_spec": False},
    {"id": "3_DualPH_NoLocalStats",
     "tda_idx": IDX_POS_VIEW + IDX_NEG_VIEW, "use_spec": False},
    {"id": "4_LocalDirStats_Only", "tda_idx": IDX_LOCAL_DIR, "use_spec": False},
    {"id": "5_H0_Components_Only", "tda_idx": IDX_H0_ALL, "use_spec": False},
    {"id": "6_H1_Cycles_Only", "tda_idx": IDX_H1_ALL, "use_spec": False},
    {"id": "7_Lifetimes_Only", "tda_idx": IDX_LIFETIMES, "use_spec": False},
    {"id": "8_CountsAndBirths_Only",
     "tda_idx": IDX_COUNTS_BIRTHS, "use_spec": False},
    {"id": "9_Full_66D_TDA_Only",
     "tda_idx": list(range(66)), "use_spec": False},
    {"id": "10_Full_66D_Fusion",
     "tda_idx": list(range(66)), "use_spec": True},
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def safe_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if np.unique(y_true).size < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def safe_average_precision(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if np.unique(y_true).size < 2:
        return float("nan")
    return float(average_precision_score(y_true, y_score))


def find_best_val_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> tuple:
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    candidates = np.concatenate(([0.0], thresholds.astype(np.float64), [1.0]))
    best_threshold = 0.5
    best_score = -1.0
    for threshold in candidates:
        pred = (y_prob >= threshold).astype(np.int64)
        score = f1_score(
            y_true, pred, average="macro", zero_division=0
        )
        if score > best_score or (
            score == best_score and abs(threshold - 0.5) < abs(best_threshold - 0.5)
        ):
            best_score = score
            best_threshold = float(threshold)
    return best_threshold, float(best_score)


def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    y_reg_true: np.ndarray,
    y_reg_pred: np.ndarray,
    threshold: float,
) -> Dict[str, float]:
    y_pred = (y_prob >= threshold).astype(np.int64)
    y_true_neg = 1 - y_true
    y_prob_neg = 1.0 - y_prob
    y_pred_neg = 1 - y_pred

    if y_reg_pred is None:
        rmse = float("nan")
        mae = float("nan")
    else:
        true_rating = y_reg_true * 10.0
        pred_rating = y_reg_pred * 10.0
        rmse = float(np.sqrt(mean_squared_error(true_rating, pred_rating)))
        mae = float(mean_absolute_error(true_rating, pred_rating))

    return {
        "AUROC": safe_auc(y_true, y_prob),
        "PR_AUC_Neg": safe_average_precision(y_true_neg, y_prob_neg),
        "Macro_F1": float(f1_score(
            y_true, y_pred, average="macro", zero_division=0
        )),
        "Micro_F1": float(f1_score(
            y_true, y_pred, average="micro", zero_division=0
        )),
        "Binary_F1_Neg": float(f1_score(
            y_true_neg, y_pred_neg, pos_label=1, zero_division=0
        )),
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "RMSE": rmse,
        "MAE": mae,
        "Precision_Neg": float(precision_score(
            y_true_neg, y_pred_neg, pos_label=1, zero_division=0
        )),
        "Recall_Neg": float(recall_score(
            y_true_neg, y_pred_neg, pos_label=1, zero_division=0
        )),
    }


def mean_std(values) -> tuple:
    arr = np.asarray(values, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return float("nan"), float("nan")
    return float(finite.mean()), float(finite.std())


# ---------------------------------------------------------------------
# Model: same modality encoders, fusion head and output heads as M5.
# Only the selected TDA input columns (and spectral modality switch) vary.
# ---------------------------------------------------------------------
class ModularMagTopoModel(nn.Module):
    def __init__(
        self,
        spec_dim: int,
        tda_dim: int,
        use_spec: bool,
        hidden_dim: int = HIDDEN_DIM,
        dropout: float = DROPOUT,
    ):
        super().__init__()
        if tda_dim <= 0:
            raise ValueError("Each M6 experiment must select TDA features.")

        self.use_spec = use_spec

        if use_spec:
            self.node_encoder = nn.Sequential(
                nn.Linear(spec_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
            )
            self.spec_proj = nn.Sequential(
                nn.Linear(4 * hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )

        if tda_dim == 66:
            branch_dim = hidden_dim // 3
            self.tda_groups = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(28, branch_dim),
                    nn.LayerNorm(branch_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                ),
                nn.Sequential(
                    nn.Linear(28, branch_dim),
                    nn.LayerNorm(branch_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                ),
                nn.Sequential(
                    nn.Linear(10, branch_dim),
                    nn.LayerNorm(branch_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                ),
            ])
            tda_output_dim = 3 * branch_dim
            self.tda_encoder = None
        else:
            tda_hidden = hidden_dim
            self.tda_encoder = nn.Sequential(
                nn.Linear(tda_dim, tda_hidden),
                nn.LayerNorm(tda_hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(tda_hidden, tda_hidden),
                nn.LayerNorm(tda_hidden),
                nn.GELU(),
            )
            tda_output_dim = tda_hidden
            self.tda_groups = None

        self.tda_proj = nn.Sequential(
            nn.Linear(tda_output_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        if use_spec:
            self.gate_layer = nn.Linear(2 * hidden_dim, hidden_dim)
            self.fusion_net = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
        else:
            self.gate_layer = None
            self.fusion_net = nn.Identity()

        self.sign_hidden = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.reg_hidden = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.sign_head = nn.Linear(hidden_dim, 1)
        self.reg_head = nn.Linear(hidden_dim, 1)

    def forward(self, x_spec, u, v, x_tda):
        if self.use_spec:
            node_h = self.node_encoder(x_spec)
            hu, hv = node_h[u], node_h[v]
            spec_h = self.spec_proj(torch.cat(
                [hu, hv, torch.abs(hu - hv), hu * hv], dim=-1
            ))
        else:
            spec_h = None

        if self.tda_groups is not None:
            tda_h = torch.cat([
                self.tda_groups[0](x_tda[:, 0:28]),
                self.tda_groups[1](x_tda[:, 28:56]),
                self.tda_groups[2](x_tda[:, 56:66]),
            ], dim=-1)
        else:
            tda_h = self.tda_encoder(x_tda)
        tda_h = self.tda_proj(tda_h)

        if spec_h is not None:
            gate = torch.sigmoid(
                self.gate_layer(torch.cat([spec_h, tda_h], dim=-1))
            )
            fused = gate * spec_h + (1.0 - gate) * tda_h
            fused = self.fusion_net(fused) + fused
        else:
            fused = tda_h

        sign_logit = self.sign_head(self.sign_hidden(fused)).squeeze(-1)
        reg_pred = torch.tanh(self.reg_head(self.reg_hidden(fused))).squeeze(-1)
        return sign_logit, reg_pred


# ---------------------------------------------------------------------
# Data loading and leakage / alignment audits
# ---------------------------------------------------------------------
def load_bundle(dataset_name: str, device: torch.device) -> dict:
    paths = {
        "m1": os.path.join(DATA_DIR, f"{dataset_name}_m1_splits.pt"),
        "m2": os.path.join(DATA_DIR, f"{dataset_name}_m2_causal_magnetic.pt"),
        "m3": os.path.join(DATA_DIR, f"{dataset_name}_m3_exact_tda.pt"),
    }
    for path in paths.values():
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Required artifact not found: {path}")

    m1 = torch.load(paths["m1"], map_location="cpu", weights_only=False)
    m2 = torch.load(paths["m2"], map_location="cpu", weights_only=False)
    m3 = torch.load(paths["m3"], map_location="cpu", weights_only=False)

    edge_index = m1["edge_index"].long()
    edge_weight = m1["edge_weight"].float()
    spec_context_mask = m2["spec_context_mask"].bool()
    train_mask = m2["train_sup_mask"].bool()
    val_mask = m1["val_mask"].bool()
    test_mask = m1["test_mask"].bool()

    y_binary = (
        m1["y_binary"].long()
        if "y_binary" in m1 else (edge_weight > 0).long()
    )
    y_reg = (
        m1["y_reg"].float()
        if "y_reg" in m1 else (edge_weight / 10.0).float()
    )
    x_spec = m2["joint_embedding"].float()
    x_tda_raw = m3["tda_features"].float()

    n_events = edge_index.shape[1]
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError("M1 edge_index must have shape [2, num_events].")
    event_tensors = [
        edge_weight, y_binary, y_reg, spec_context_mask,
        train_mask, val_mask, test_mask,
    ]
    if any(t.numel() != n_events for t in event_tensors):
        raise ValueError("M1/M2 event-level tensor lengths do not match.")
    if x_tda_raw.ndim != 2 or x_tda_raw.shape != (n_events, 66):
        raise ValueError(
            f"Expected M3 tda_features shape ({n_events}, 66), "
            f"got {tuple(x_tda_raw.shape)}."
        )
    if x_spec.ndim != 2 or x_spec.shape[0] != m1["num_nodes"] if "num_nodes" in m1 else x_spec.ndim != 2:
        # The event endpoints below provide the authoritative node bound.
        if x_spec.ndim != 2:
            raise ValueError("M2 joint_embedding must be a 2-D node matrix.")

    if int(edge_index.min()) < 0 or int(edge_index.max()) >= x_spec.shape[0]:
        raise ValueError("M1 edge endpoint is outside the M2 node embedding matrix.")

    # The four masks form a disjoint, complete event partition.
    mask_stack = torch.stack(
        [spec_context_mask, train_mask, val_mask, test_mask], dim=0
    )
    assignment_count = mask_stack.sum(dim=0)
    if not torch.all(assignment_count == 1):
        raise ValueError(
            "Four-way partition failed: "
            f"unassigned={(assignment_count == 0).sum().item()}, "
            f"overlap={(assignment_count > 1).sum().item()}."
        )
    if "train_mask" in m1:
        if not torch.equal(m1["train_mask"].bool(), spec_context_mask | train_mask):
            raise ValueError(
                "M2 context + supervised-train masks do not reproduce M1 train_mask."
            )

    if not torch.equal(y_binary, (edge_weight > 0).long()):
        raise ValueError("Expected y_binary=1 for positive and 0 for negative ratings.")
    if not torch.isfinite(x_tda_raw).all():
        raise ValueError("M3 TDA features contain NaN or infinite values.")
    if not torch.isfinite(x_spec).all():
        raise ValueError("M2 spectral embeddings contain NaN or infinite values.")

    # Fit skew-resistant normalization on supervised-training events only.
    x_tda_log = torch.sign(x_tda_raw) * torch.log1p(torch.abs(x_tda_raw))
    tda_mean = x_tda_log[train_mask].mean(dim=0, keepdim=True)
    # Normalize the log representation, but mask features that are effectively constant.
    log_std = x_tda_log[train_mask].std(dim=0, unbiased=False, keepdim=True)
    valid_mask = (log_std > 1e-5).float()
    x_tda = (
        (x_tda_log - tda_mean) / log_std.clamp(min=1e-5)
    ) * valid_mask
    x_tda = x_tda.clamp(-10.0, 10.0)

    # Optional stored event-order checks, if present in M3.
    for key in ("edge_index", "event_edge_index"):
        if key in m3:
            stored_edges = m3[key].long()
            if stored_edges.shape != edge_index.shape or not torch.equal(stored_edges, edge_index):
                raise ValueError(
                    f"M3 {key} does not match M1 event order; refusing misaligned features."
                )
            break

    print(
        f"[Audit] {dataset_name}: events={n_events:,}, "
        f"nodes={x_spec.shape[0]:,}, "
        f"context={int(spec_context_mask.sum()):,}, "
        f"supervised={int(train_mask.sum()):,}, "
        f"val={int(val_mask.sum()):,}, test={int(test_mask.sum()):,}"
    )
    print(
        f"[Audit] feature dimensions: spectral={x_spec.shape[1]}, "
        f"TDA={x_tda.shape[1]}; four-way masks, labels and finite values: PASS"
    )

    return {
        "u": edge_index[0].to(device),
        "v": edge_index[1].to(device),
        "y_binary": y_binary.to(device),
        "y_reg": y_reg.to(device),
        "train_mask": train_mask.to(device),
        "val_mask": val_mask.to(device),
        "test_mask": test_mask.to(device),
        "x_spec": x_spec.to(device),
        "x_tda": x_tda.to(device),
        "num_nodes": x_spec.shape[0],
        "num_events": n_events,
    }


def run_experiment(
    bundle: dict,
    experiment: dict,
    device: torch.device,
    epochs: int,
) -> dict:
    tda_idx = experiment["tda_idx"]
    if len(tda_idx) == 0 or len(set(tda_idx)) != len(tda_idx):
        raise ValueError(f"Invalid feature indices for {experiment['id']}.")
    if min(tda_idx) < 0 or max(tda_idx) >= 66:
        raise ValueError(f"Out-of-range TDA feature index in {experiment['id']}.")

    # Indexing after train-only standardization preserves the same scaling
    # convention for every subset experiment.
    x_tda_sub = bundle["x_tda"][:, tda_idx]
    use_spec = experiment["use_spec"]

    train_idx = torch.where(bundle["train_mask"])[0]
    val_idx = torch.where(bundle["val_mask"])[0]
    test_idx = torch.where(bundle["test_mask"])[0]

    y_train = bundle["y_binary"][train_idx]
    n_pos = float((y_train == 1).sum().item())
    n_neg = float((y_train == 0).sum().item())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("Supervised training split must contain both classes.")

    pos_train_idx = train_idx[y_train == 1]
    neg_train_idx = train_idx[y_train == 0]
    half_batch = BATCH_SIZE // 2

    runs: List[dict] = []
    for seed in SEEDS:
        set_seed(seed)
        model = ModularMagTopoModel(
            spec_dim=bundle["x_spec"].shape[1],
            tda_dim=len(tda_idx),
            use_spec=use_spec,
        ).to(device)
        parameter_count = sum(
            p.numel() for p in model.parameters() if p.requires_grad
        )

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=LEARNING_RATE,
            weight_decay=WEIGHT_DECAY,
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=0.5,
            patience=PLATEAU_PATIENCE,
        )

        best_val_score = -float("inf")
        best_state = None
        best_threshold = 0.5
        best_epoch = 0
        epochs_without_improvement = 0
        batches_total = 0
        both_class_batches = 0

        for epoch in range(1, epochs + 1):
            model.train()
            pos_perm = pos_train_idx[
                torch.randperm(len(pos_train_idx), device=device)
            ]
            neg_perm = neg_train_idx[
                torch.randperm(len(neg_train_idx), device=device)
            ]
            num_batches = max(
                1,
                (len(neg_perm) + half_batch - 1) // half_batch,
            )
            pos_pool = pos_perm.repeat(
                (num_batches * half_batch + len(pos_perm) - 1) // len(pos_perm)
            )
            neg_pool = neg_perm.repeat(
                (num_batches * half_batch + len(neg_perm) - 1) // len(neg_perm)
            )

            for batch_idx in range(num_batches):
                pos_chunk = pos_pool[
                    batch_idx * half_batch:(batch_idx + 1) * half_batch
                ]
                neg_chunk = neg_pool[
                    batch_idx * half_batch:(batch_idx + 1) * half_batch
                ]
                batch = torch.cat([pos_chunk, neg_chunk])
                optimizer.zero_grad(set_to_none=True)

                logits, reg_pred = model(
                    bundle["x_spec"],
                    bundle["u"][batch],
                    bundle["v"][batch],
                    x_tda_sub[batch],
                )
                yb = bundle["y_binary"][batch].float()
                yr = bundle["y_reg"][batch]

                loss_bce = F.binary_cross_entropy_with_logits(logits, yb)
                loss_reg = F.smooth_l1_loss(reg_pred, yr)
                pos_logits = logits[yb == 1]
                neg_logits = logits[yb == 0]
                if pos_logits.numel() and neg_logits.numel():
                    diff = pos_logits.unsqueeze(1) - neg_logits.unsqueeze(0)
                    loss_rank = F.softplus(-diff).mean()
                else:
                    loss_rank = logits.new_tensor(0.0)
                loss = (
                    loss_bce
                    + REGRESSION_COEFFICIENT * loss_reg
                    + ALPHA_FIXED * loss_rank
                )

                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), GRAD_CLIP_NORM
                )
                optimizer.step()

                batches_total += 1
                if torch.unique(yb).numel() == 2:
                    both_class_batches += 1

            # Checkpoint selection and threshold tuning use validation only.
            model.eval()
            with torch.no_grad():
                val_logits, _ = model(
                    bundle["x_spec"],
                    bundle["u"][val_idx],
                    bundle["v"][val_idx],
                    x_tda_sub[val_idx],
                )
                val_prob = torch.sigmoid(val_logits).cpu().numpy()
                val_true = bundle["y_binary"][val_idx].cpu().numpy()

            val_auroc = safe_auc(val_true, val_prob)
            val_neg_ap = safe_average_precision(1 - val_true, 1.0 - val_prob)
            if not np.isfinite(val_auroc) or not np.isfinite(val_neg_ap):
                continue
            threshold, val_macro_f1 = find_best_val_threshold(val_true, val_prob)
            val_score = (
                0.4 * val_auroc
                + 0.3 * val_neg_ap
                + 0.3 * val_macro_f1
            )
            scheduler.step(val_score)

            if val_score > best_val_score:
                best_val_score = float(val_score)
                best_threshold = threshold
                best_epoch = epoch
                epochs_without_improvement = 0
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
                    break

        if best_state is None:
            raise RuntimeError(
                f"No valid validation checkpoint for {experiment['id']}, seed={seed}."
            )

        model.load_state_dict(best_state)
        model.to(device)
        model.eval()
        with torch.no_grad():
            val_logits, val_reg = model(
                bundle["x_spec"],
                bundle["u"][val_idx],
                bundle["v"][val_idx],
                x_tda_sub[val_idx],
            )
            test_logits, test_reg = model(
                bundle["x_spec"],
                bundle["u"][test_idx],
                bundle["v"][test_idx],
                x_tda_sub[test_idx],
            )

        val_metrics = compute_metrics(
            bundle["y_binary"][val_idx].cpu().numpy(),
            torch.sigmoid(val_logits).cpu().numpy(),
            bundle["y_reg"][val_idx].cpu().numpy(),
            val_reg.cpu().numpy(),
            best_threshold,
        )
        test_metrics = compute_metrics(
            bundle["y_binary"][test_idx].cpu().numpy(),
            torch.sigmoid(test_logits).cpu().numpy(),
            bundle["y_reg"][test_idx].cpu().numpy(),
            test_reg.cpu().numpy(),
            best_threshold,
        )

        runs.append({
            "seed": seed,
            "best_epoch": best_epoch,
            "threshold": best_threshold,
            "best_validation_selection_score": best_val_score,
            "parameter_count": parameter_count,
            "both_class_batch_fraction": (
                both_class_batches / max(1, batches_total)
            ),
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
        })

        print(
            f"  seed={seed:3d} epoch={best_epoch:3d} "
            f"th={best_threshold:.2f} params={parameter_count:,} | "
            f"VAL AUC={val_metrics['AUROC']:.4f} "
            f"NegPR={val_metrics['PR_AUC_Neg']:.4f} "
            f"MacroF1={val_metrics['Macro_F1']:.4f} | "
            f"TEST AUC={test_metrics['AUROC']:.4f} "
            f"NegPR={test_metrics['PR_AUC_Neg']:.4f} "
            f"MacroF1={test_metrics['Macro_F1']:.4f} "
            f"NegF1={test_metrics['Binary_F1_Neg']:.4f} "
            f"RMSE={test_metrics['RMSE']:.4f} "
            f"MAE={test_metrics['MAE']:.4f}"
        )

    metric_names = list(runs[0]["test_metrics"].keys())
    val_summary = {
        name: mean_std([run["val_metrics"][name] for run in runs])
        for name in metric_names
    }
    test_summary = {
        name: mean_std([run["test_metrics"][name] for run in runs])
        for name in metric_names
    }

    return {
        "id": experiment["id"],
        "tda_indices": list(tda_idx),
        "tda_dim": len(tda_idx),
        "use_spec": use_spec,
        "alpha_fixed": ALPHA_FIXED,
        "val_summary": val_summary,
        "test_summary": test_summary,
        "runs": runs,
    }


def run_milestone6(dataset_name: str, epochs: int) -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle = load_bundle(dataset_name, device)

    print("=" * 118)
    print(
        f"MILESTONE 6: TDA COMPONENT ABLATIONS | "
        f"{dataset_name.upper()} | seeds={SEEDS} | device={device}"
    )
    print("=" * 118)

    results = {}
    for experiment in M6_EXPERIMENTS:
        print(
            f"\n--- {experiment['id']} "
            f"(TDA dims={len(experiment['tda_idx'])}, "
            f"spectral={'yes' if experiment['use_spec'] else 'no'}) ---"
        )
        results[experiment["id"]] = run_experiment(
            bundle, experiment, device, epochs
        )

    print("\n" + "=" * 142)
    print(f"CONSOLIDATED FIVE-SEED TEST RESULTS: {dataset_name.upper()}")
    print("=" * 142)
    print(
        f"{'Experiment':26s} | {'Dim':>4s} | {'Spec':>4s} | "
        f"{'AUROC':>15s} | {'Neg-PR':>15s} | {'Macro-F1':>15s} | "
        f"{'Micro-F1':>15s} | {'Neg-F1':>15s} | {'Accuracy':>15s} | "
        f"{'RMSE':>13s} | {'MAE':>13s}"
    )
    print("-" * 142)

    for experiment in M6_EXPERIMENTS:
        result = results[experiment["id"]]
        summary = result["test_summary"]

        def fmt(metric):
            mean, std = summary[metric]
            return f"{mean:.4f}±{std:.4f}" if np.isfinite(mean) else "N/A"

        print(
            f"{result['id']:26s} | {result['tda_dim']:4d} | "
            f"{'yes' if result['use_spec'] else 'no':>4s} | "
            f"{fmt('AUROC'):>15s} | {fmt('PR_AUC_Neg'):>15s} | "
            f"{fmt('Macro_F1'):>15s} | {fmt('Micro_F1'):>15s} | "
            f"{fmt('Binary_F1_Neg'):>15s} | {fmt('Accuracy'):>15s} | "
            f"{fmt('RMSE'):>13s} | {fmt('MAE'):>13s}"
        )

    out_path = os.path.join(
        RESULTS_DIR, f"{dataset_name}_m6_tda_ablations.pt"
    )
    torch.save({
        "milestone": "M6_TDA_COMPONENT_ABLATIONS",
        "dataset": dataset_name,
        "seeds": SEEDS,
        "epochs": epochs,
        "batch_size": BATCH_SIZE,
        "hidden_dim": HIDDEN_DIM,
        "dropout": DROPOUT,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "regression_coefficient": REGRESSION_COEFFICIENT,
        "alpha_fixed": ALPHA_FIXED,
        "experiments": results,
    }, out_path)

    print("=" * 142)
    print(f"Saved M6 results -> {out_path}")
    print("Existing *_m4_results.pt and *_m5_ablations.pt files were not modified.")


def parse_args():
    parser = argparse.ArgumentParser(
        description="M6 TDA feature-group ablations for MagTopo-SGNN."
    )
    parser.add_argument(
        "--datasets", nargs="+", choices=DATASETS, default=DATASETS,
        help="Datasets to run (default: both)."
    )
    parser.add_argument(
        "--epochs", type=int, default=EPOCHS,
        help=f"Training epochs per seed/configuration (default: {EPOCHS})."
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.epochs <= 0:
        raise ValueError("--epochs must be positive.")
    for dataset in args.datasets:
        run_milestone6(dataset, args.epochs)
