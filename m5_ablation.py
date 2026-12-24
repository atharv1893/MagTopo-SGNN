#!/usr/bin/env python3
"""
M5: Controlled component ablations for MagTopo-SGNN.

Experiments:
 A_Spectral_Only : magnetic spectral embeddings + regression
 B_TDA_Only      : exact persistent-homology features + regression
 C_Full_Fusion   : spectral + TDA + regression
 D_Fusion_NoReg  : spectral + TDA, classification only

The script:
 - Uses the causal M2 and exact M3 artifacts.
 - Fits TDA normalization on supervised-training events only.
 - Selects checkpoints and thresholds using validation data only.
 - Evaluates each seed independently on the test set.
 - Reports ensemble diagnostics separately (not as the primary result).
 - Does not report RMSE/MAE for D_Fusion_NoReg.
 - Saves M5 files without overwriting M4 results.

Run from the repository root:
    python -u m5_ablation.py
"""

import os
import random
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    accuracy_score,
    mean_squared_error,
    mean_absolute_error,
)

# ============================================================
# CONFIGURATION
# ============================================================
DATA_DIR = "./data_processed"
RESULTS_DIR = "./results"

DATASETS = ["bitcoinalpha", "bitcoinotc"]
SEEDS = [42, 102, 202, 303, 404]

# M4 selected alpha=0 for both datasets. Therefore no pairwise
# ranking-loss term is included in these controlled ablations.
ALPHA_FIXED = 0.0

EPOCHS = 120
BATCH_SIZE = 512
HIDDEN_DIM = 128
DROPOUT = 0.3
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-3
REGRESSION_COEFFICIENT = 0.5
GRAD_CLIP_NORM = 2.0

# These indices came from the feature layout assumed in the supplied
# diagnostic. Confirm them against the M3 feature-construction code
# before interpreting these particular structural summaries.
TDA_DIAG_INDICES = {
    "negative_view_h1_mean_lifetime": 50,
    "negative_edge_ratio": 59,
    "target_in_negative_ratio": 64,
}

ABLATION_CONFIGS = [
    {"id": "A_Spectral_Only", "use_spec": True,  "use_tda": False, "use_reg": True},
    {"id": "B_TDA_Only",      "use_spec": False, "use_tda": True,  "use_reg": True},
    {"id": "C_Full_Fusion",   "use_spec": True,  "use_tda": True,  "use_reg": True},
    {"id": "D_Fusion_NoReg",  "use_spec": True,  "use_tda": True,  "use_reg": False},
]


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def safe_auc(y_true, y_prob):
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_prob))


def safe_average_precision(y_true, y_score):
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(average_precision_score(y_true, y_score))


# ============================================================
# 1. MODULAR ABLATION MODEL
# ============================================================
class ModularMagTopoModel(nn.Module):
    def __init__(
        self,
        spec_dim: int,
        tda_dim: int,
        use_spec: bool,
        use_tda: bool,
        use_reg: bool,
        hidden_dim: int = HIDDEN_DIM,
        dropout: float = DROPOUT,
    ):
        super().__init__()
        if not (use_spec or use_tda):
            raise ValueError("At least one modality must be enabled.")

        self.use_spec = use_spec
        self.use_tda = use_tda
        self.use_reg = use_reg

        fusion_in_dim = 0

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
            # [h_u, h_v, |h_u-h_v|, h_u*h_v]
            fusion_in_dim += 4 * hidden_dim

        if use_tda:
            tda_hidden = hidden_dim // 2
            self.tda_encoder = nn.Sequential(
                nn.Linear(tda_dim, tda_hidden),
                nn.LayerNorm(tda_hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(tda_hidden, tda_hidden),
                nn.LayerNorm(tda_hidden),
                nn.GELU(),
            )
            fusion_in_dim += tda_hidden

        self.fusion_net = nn.Sequential(
            nn.Linear(fusion_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.sign_head = nn.Linear(hidden_dim, 1)

        # Do not create an untrained regression head for NoReg.
        self.reg_head = nn.Linear(hidden_dim, 1) if use_reg else None

    def forward(self, x_spec, u, v, x_tda):
        parts = []

        if self.use_spec:
            node_h = self.node_encoder(x_spec)
            hu, hv = node_h[u], node_h[v]
            parts.append(torch.cat(
                [hu, hv, torch.abs(hu - hv), hu * hv], dim=-1
            ))

        if self.use_tda:
            parts.append(self.tda_encoder(x_tda))

        fused = self.fusion_net(torch.cat(parts, dim=-1))
        sign_logit = self.sign_head(fused).squeeze(-1)

        reg_pred = None
        if self.reg_head is not None:
            reg_pred = torch.tanh(self.reg_head(fused)).squeeze(-1)

        return sign_logit, reg_pred


# ============================================================
# 2. THRESHOLDING AND METRICS
# ============================================================
def find_best_val_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    best_threshold = 0.5
    best_score = -1.0

    for threshold in np.linspace(0.05, 0.95, 91):
        prediction = (y_prob >= threshold).astype(np.int64)
        score = f1_score(
            y_true, prediction, average="macro", zero_division=0
        )
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)

    return best_threshold


def compute_split_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    y_reg_true: np.ndarray,
    y_reg_pred,
    threshold: float,
) -> dict:
    y_pred = (y_prob >= threshold).astype(np.int64)

    # Class 0 represents a negative rating; class 1 represents positive.
    y_true_neg = 1 - y_true
    y_prob_neg = 1.0 - y_prob
    y_pred_neg = 1 - y_pred

    metrics = {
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
        "Precision_Neg": float(precision_score(
            y_true_neg, y_pred_neg, pos_label=1, zero_division=0
        )),
        "Recall_Neg": float(recall_score(
            y_true_neg, y_pred_neg, pos_label=1, zero_division=0
        )),
        "Accuracy": float(accuracy_score(y_true, y_pred)),
    }

    if y_reg_pred is None:
        metrics["RMSE"] = float("nan")
        metrics["MAE"] = float("nan")
    else:
        true_original_scale = y_reg_true * 10.0
        pred_original_scale = y_reg_pred * 10.0
        metrics["RMSE"] = float(np.sqrt(mean_squared_error(
            true_original_scale, pred_original_scale
        )))
        metrics["MAE"] = float(mean_absolute_error(
            true_original_scale, pred_original_scale
        ))

    return metrics


def mean_std(values):
    arr = np.asarray(values, dtype=np.float64)
    return float(np.nanmean(arr)), float(np.nanstd(arr))


# ============================================================
# 3. DATA LOADER AND INTEGRITY CHECKS
# ============================================================
def load_dataset_bundle(dataset_name: str, device: torch.device) -> dict:
    m1_path = os.path.join(DATA_DIR, f"{dataset_name}_m1_splits.pt")
    m2_path = os.path.join(DATA_DIR, f"{dataset_name}_m2_causal_magnetic.pt")
    m3_path = os.path.join(DATA_DIR, f"{dataset_name}_m3_exact_tda.pt")

    for path in (m1_path, m2_path, m3_path):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Required artifact not found: {path}")

    m1 = torch.load(m1_path, map_location="cpu", weights_only=False)
    m2 = torch.load(m2_path, map_location="cpu", weights_only=False)
    m3 = torch.load(m3_path, map_location="cpu", weights_only=False)

    edge_index = m1["edge_index"].long()
    edge_weight = m1["edge_weight"].float()
    # M2 deliberately divides the original M1 training period into:
    #   (1) spectral-context events, used only to construct M2 embeddings
    #   (2) supervised-training events, used to fit the M4/M5 predictor
    # Therefore supervised-train + validation + test do NOT cover every
    # event. The spectral-context events must be included in the partition
    # audit, but must NOT be used as supervised training examples.
    spec_context_mask = m2["spec_context_mask"].bool()
    train_mask = m2["train_sup_mask"].bool()
    val_mask = m1["val_mask"].bool()
    test_mask = m1["test_mask"].bool()

    y_binary = (
        m1["y_binary"].long()
        if "y_binary" in m1
        else (edge_weight > 0).long()
    )
    y_reg = (
        m1["y_reg"].float()
        if "y_reg" in m1
        else (edge_weight / 10.0).float()
    )

    x_spec = m2["joint_embedding"].float()
    x_tda_raw = m3["tda_features"].float()
    is_spec_active = m2["is_spec_active"].bool()

    n_events = edge_index.shape[1]
    if edge_index.shape[0] != 2:
        raise ValueError("M1 edge_index must have shape [2, num_events].")
    if not (
        len(edge_weight) == len(y_binary) == len(y_reg)
        == len(train_mask) == len(val_mask) == len(test_mask)
        == x_tda_raw.shape[0] == n_events
    ):
        raise ValueError(
            f"{dataset_name}: event-count mismatch between M1/M2/M3 artifacts."
        )
    if x_spec.shape[0] != len(is_spec_active):
        raise ValueError("M2 embedding and is_spec_active node counts differ.")
    if x_tda_raw.ndim != 2 or x_tda_raw.shape[1] != 66:
        raise ValueError(
            f"Expected exact 66-dimensional M3 features; got {tuple(x_tda_raw.shape)}"
        )

    # Four-way event partition audit:
    # spectral context + supervised train + validation + test = all events.
    # The first two together must reproduce the original M1 training split.
    masks = torch.stack(
        [spec_context_mask, train_mask, val_mask, test_mask], dim=0
    )
    if torch.any(masks.sum(dim=0) > 1):
        raise ValueError(
            "Spectral-context, supervised-train, validation and test masks overlap."
        )
    if not torch.all(masks.sum(dim=0) == 1):
        unassigned = int((masks.sum(dim=0) == 0).sum().item())
        multiply_assigned = int((masks.sum(dim=0) > 1).sum().item())
        raise ValueError(
            "Four-way event partition is incomplete or overlapping: "
            f"unassigned={unassigned}, multiply_assigned={multiply_assigned}."
        )

    if "train_mask" in m1:
        original_train_mask = m1["train_mask"].bool()
        reconstructed_train_mask = spec_context_mask | train_mask
        if not torch.equal(original_train_mask, reconstructed_train_mask):
            raise ValueError(
                "M2 spectral-context + supervised-train masks do not reproduce "
                "the original M1 training mask."
            )

    if not torch.all((y_binary == 0) | (y_binary == 1)):
        raise ValueError("Binary labels must be encoded as 0/1.")
    if not torch.equal(y_binary, (edge_weight > 0).long()):
        raise ValueError(
            "Expected y_binary=1 for positive ratings and 0 for negative ratings."
        )

    # Fit preprocessing on supervised training events only.
    tda_mean = x_tda_raw[train_mask].mean(dim=0, keepdim=True)
    tda_std = x_tda_raw[train_mask].std(
        dim=0, unbiased=False, keepdim=True
    ).clamp(min=1e-6)
    x_tda_norm = (x_tda_raw - tda_mean) / tda_std

    u_cpu = edge_index[0].long()
    v_cpu = edge_index[1].long()
    n_nodes = x_spec.shape[0]
    if int(torch.max(edge_index)) >= n_nodes or int(torch.min(edge_index)) < 0:
        raise ValueError("M1 edge indices are incompatible with M2 node embeddings.")

    print(
        f"[Audit] {dataset_name}: events={n_events:,}, nodes={n_nodes:,}, "
        f"context={int(spec_context_mask.sum()):,}, "
        f"supervised={int(train_mask.sum())}, val={int(val_mask.sum())}, "
        f"test={int(test_mask.sum())}"
    )
    print(
        f"[Audit] feature dimensions: spectral={x_spec.shape[1]}, "
        f"TDA={x_tda_raw.shape[1]}; masks and labels: PASS"
    )

    return {
        "u": u_cpu.to(device),
        "v": v_cpu.to(device),
        "y_binary": y_binary.to(device),
        "y_reg": y_reg.to(device),
        "spec_context_mask": spec_context_mask.to(device),
        "train_mask": train_mask.to(device),
        "val_mask": val_mask.to(device),
        "test_mask": test_mask.to(device),
        "x_spec": x_spec.to(device),
        "x_tda": x_tda_norm.to(device),
        "x_tda_raw": x_tda_raw.numpy(),
        "is_spec_active": is_spec_active.numpy(),
        "u_cpu": u_cpu.numpy(),
        "v_cpu": v_cpu.numpy(),
        "y_cpu": y_binary.numpy(),
        "train_cpu": train_mask.numpy(),
        "val_cpu": val_mask.numpy(),
        "test_cpu": test_mask.numpy(),
    }


# ============================================================
# 4. ONE SEED / ONE ABLATION
# ============================================================
def run_single_ablation_seed(
    bundle: dict,
    cfg: dict,
    seed: int,
    device: torch.device,
):
    set_seed(seed)

    model = ModularMagTopoModel(
        spec_dim=bundle["x_spec"].shape[1],
        tda_dim=bundle["x_tda"].shape[1],
        use_spec=cfg["use_spec"],
        use_tda=cfg["use_tda"],
        use_reg=cfg["use_reg"],
    ).to(device)

    parameter_count = sum(p.numel() for p in model.parameters() if p.requires_grad)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=EPOCHS
    )

    train_idx = torch.where(bundle["train_mask"])[0]
    val_idx = torch.where(bundle["val_mask"])[0]
    test_idx = torch.where(bundle["test_mask"])[0]

    y_train = bundle["y_binary"][train_idx]
    n_pos = float((y_train == 1).sum().item())
    n_neg = float((y_train == 0).sum().item())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("Supervised training split must contain both classes.")

    # y=1 is the majority positive-rating class. This weight downweights
    # that class so the aggregate BCE contribution is less imbalanced.
    pos_weight = torch.tensor(
        [n_neg / n_pos], dtype=torch.float32, device=device
    )

    best_val_score = -float("inf")
    best_state = None
    best_threshold = 0.5
    best_epoch = 0
    batch_count = int(np.ceil(len(train_idx) / BATCH_SIZE))
    both_class_batches_total = 0
    batches_total = 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        permutation = train_idx[
            torch.randperm(len(train_idx), device=device)
        ]

        for start in range(0, len(permutation), BATCH_SIZE):
            batch = permutation[start:start + BATCH_SIZE]
            optimizer.zero_grad(set_to_none=True)

            logits, reg_pred = model(
                bundle["x_spec"],
                bundle["u"][batch],
                bundle["v"][batch],
                bundle["x_tda"][batch],
            )

            yb = bundle["y_binary"][batch].float()
            yr = bundle["y_reg"][batch]

            loss_bce = F.binary_cross_entropy_with_logits(
                logits, yb, pos_weight=pos_weight
            )

            if cfg["use_reg"]:
                if reg_pred is None:
                    raise RuntimeError("Regression head unexpectedly missing.")
                loss_reg = F.smooth_l1_loss(reg_pred, yr)
                loss = loss_bce + REGRESSION_COEFFICIENT * loss_reg
            else:
                loss = loss_bce

            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), GRAD_CLIP_NORM
            )
            optimizer.step()

            batches_total += 1
            if torch.unique(yb).numel() == 2:
                both_class_batches_total += 1

        scheduler.step()

        # Validation-only checkpoint selection.
        model.eval()
        with torch.no_grad():
            val_logits, _ = model(
                bundle["x_spec"],
                bundle["u"][val_idx],
                bundle["v"][val_idx],
                bundle["x_tda"][val_idx],
            )
            val_prob = torch.sigmoid(val_logits).cpu().numpy()
            val_true = bundle["y_binary"][val_idx].cpu().numpy()

        val_auroc = safe_auc(val_true, val_prob)
        val_neg_prauc = safe_average_precision(
            1 - val_true, 1.0 - val_prob
        )
        val_score = 0.5 * (val_auroc + val_neg_prauc)

        if np.isfinite(val_score) and val_score > best_val_score:
            best_val_score = val_score
            best_threshold = find_best_val_threshold(val_true, val_prob)
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

    if best_state is None:
        raise RuntimeError("No valid validation checkpoint was selected.")

    model.load_state_dict(best_state)
    model.to(device)
    model.eval()

    with torch.no_grad():
        val_logits, val_reg_pred = model(
            bundle["x_spec"],
            bundle["u"][val_idx],
            bundle["v"][val_idx],
            bundle["x_tda"][val_idx],
        )
        test_logits, test_reg_pred = model(
            bundle["x_spec"],
            bundle["u"][test_idx],
            bundle["v"][test_idx],
            bundle["x_tda"][test_idx],
        )

    val_prob_np = torch.sigmoid(val_logits).cpu().numpy()
    test_prob_np = torch.sigmoid(test_logits).cpu().numpy()

    val_reg_np = (
        val_reg_pred.cpu().numpy() if val_reg_pred is not None else None
    )
    test_reg_np = (
        test_reg_pred.cpu().numpy() if test_reg_pred is not None else None
    )

    val_metrics = compute_split_metrics(
        bundle["y_binary"][val_idx].cpu().numpy(),
        val_prob_np,
        bundle["y_reg"][val_idx].cpu().numpy(),
        val_reg_np,
        best_threshold,
    )
    test_metrics = compute_split_metrics(
        bundle["y_binary"][test_idx].cpu().numpy(),
        test_prob_np,
        bundle["y_reg"][test_idx].cpu().numpy(),
        test_reg_np,
        best_threshold,
    )

    return {
        "seed": seed,
        "best_epoch": best_epoch,
        "threshold": best_threshold,
        "best_validation_selection_score": float(best_val_score),
        "parameter_count": parameter_count,
        "both_class_batch_fraction": (
            both_class_batches_total / max(1, batches_total)
        ),
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "val_prob": val_prob_np,
        "test_prob": test_prob_np,
    }


# ============================================================
# 5. GENERALIZATION-GAP DIAGNOSTIC
# ============================================================
def run_generalization_gap_diagnostic(
    dataset_name: str,
    bundle: dict,
    full_fusion_runs: list,
):
    print("=" * 84)
    print(f"ENSEMBLE GENERALIZATION DIAGNOSTIC: {dataset_name.upper()}")
    print("=" * 84)

    # Descriptive ensemble: average probabilities, then select a single
    # threshold on averaged VALIDATION probabilities only.
    val_probs = np.mean(
        [run["val_prob"] for run in full_fusion_runs], axis=0
    )
    test_probs = np.mean(
        [run["test_prob"] for run in full_fusion_runs], axis=0
    )

    y_val = bundle["y_cpu"][bundle["val_cpu"]]
    y_test = bundle["y_cpu"][bundle["test_cpu"]]
    ensemble_threshold = find_best_val_threshold(y_val, val_probs)

    val_pred_neg = (val_probs < ensemble_threshold).astype(np.int64)
    test_pred_neg = (test_probs < ensemble_threshold).astype(np.int64)

    print(
        f"Ensemble threshold selected on validation only: "
        f"{ensemble_threshold:.2f}"
    )
    print("1. Negative-rating precision/recall:")
    for label, y, pred in [
        ("VAL ", y_val, val_pred_neg),
        ("TEST", y_test, test_pred_neg),
    ]:
        y_neg = 1 - y
        print(
            f"   {label} NegRate={y_neg.mean()*100:5.1f}% | "
            f"NegPrecision={precision_score(y_neg, pred, zero_division=0):.4f} | "
            f"NegRecall={recall_score(y_neg, pred, zero_division=0):.4f} | "
            f"PredNegRate={pred.mean()*100:5.1f}%"
        )

    print("\n2. Positive-trust probability distribution:")
    for label, probs in [("VAL ", val_probs), ("TEST", test_probs)]:
        q10, q50, q90 = np.quantile(probs, [0.10, 0.50, 0.90])
        print(
            f"   {label} Mean={probs.mean():.4f} | Std={probs.std():.4f} | "
            f"P10={q10:.4f} | Median={q50:.4f} | P90={q90:.4f}"
        )

    print("\n3. Test performance by spectral-context presence:")
    u_test = bundle["u_cpu"][bundle["test_cpu"]]
    v_test = bundle["v_cpu"][bundle["test_cpu"]]
    active = bundle["is_spec_active"]
    both_seen = active[u_test] & active[v_test]
    one_seen = active[u_test] ^ active[v_test]
    neither_seen = (~active[u_test]) & (~active[v_test])

    for group_name, group_mask in [
        ("Both_In_Context", both_seen),
        ("One_In_Context", one_seen),
        ("Neither_In_Context", neither_seen),
    ]:
        count = int(group_mask.sum())
        if count == 0:
            print(f"   {group_name:20s} N=0")
            continue

        group_y = y_test[group_mask]
        group_prob = test_probs[group_mask]
        auc = safe_auc(group_y, group_prob)
        neg_ap = safe_average_precision(1 - group_y, 1 - group_prob)
        print(
            f"   {group_name:20s} N={count:5d} "
            f"({count/len(y_test)*100:5.1f}%) | "
            f"NegRate={(1-group_y).mean()*100:5.1f}% | "
            f"AUROC={auc:.4f} | Neg-PR-AUC={neg_ap:.4f}"
        )

    print("\n4. Selected raw TDA summaries by split:")
    x_raw = bundle["x_tda_raw"]
    idx_h1 = TDA_DIAG_INDICES["negative_view_h1_mean_lifetime"]
    idx_neg_ratio = TDA_DIAG_INDICES["negative_edge_ratio"]
    idx_target_neg = TDA_DIAG_INDICES["target_in_negative_ratio"]

    if max(idx_h1, idx_neg_ratio, idx_target_neg) >= x_raw.shape[1]:
        print("   Skipped: configured TDA diagnostic index is out of range.")
    else:
        for split_name, split_mask in [
            ("Supervised train", bundle["train_cpu"]),
            ("Validation", bundle["val_cpu"]),
            ("Test", bundle["test_cpu"]),
        ]:
            neg_events = split_mask & (bundle["y_cpu"] == 0)
            pos_events = split_mask & (bundle["y_cpu"] == 1)

            if neg_events.sum() == 0 or pos_events.sum() == 0:
                print(f"   {split_name}: insufficient class examples.")
                continue

            print(
                f"   {split_name:16s} NegN={int(neg_events.sum()):5d} | "
                f"NegH1Life(on neg events)="
                f"{x_raw[neg_events, idx_h1].mean():.4f} | "
                f"NegEdgeRatio(on neg events)="
                f"{x_raw[neg_events, idx_neg_ratio].mean():.4f} | "
                f"TargetInNegRatio (neg vs pos)="
                f"{x_raw[neg_events, idx_target_neg].mean():.4f} vs "
                f"{x_raw[pos_events, idx_target_neg].mean():.4f}"
            )

    print("=" * 84 + "\n")

    return {
        "ensemble_threshold": float(ensemble_threshold),
        "val_ensemble_auroc": safe_auc(y_val, val_probs),
        "val_ensemble_neg_pr_auc": safe_average_precision(1-y_val, 1-val_probs),
        "test_ensemble_auroc": safe_auc(y_test, test_probs),
        "test_ensemble_neg_pr_auc": safe_average_precision(1-y_test, 1-test_probs),
    }


# ============================================================
# 6. SUMMARY AND MILESTONE RUNNER
# ============================================================
def summarize_runs(runs):
    metric_keys = list(runs[0]["test_metrics"].keys())
    val_summary = {}
    test_summary = {}

    for metric in metric_keys:
        val_mean, val_std = mean_std([
            run["val_metrics"][metric] for run in runs
        ])
        test_mean, test_std = mean_std([
            run["test_metrics"][metric] for run in runs
        ])
        val_summary[metric] = (val_mean, val_std)
        test_summary[metric] = (test_mean, test_std)

    return val_summary, test_summary


def run_milestone5_ablations(dataset_name: str):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle = load_dataset_bundle(dataset_name, device)

    print("=" * 90)
    print(
        f"MILESTONE 5: CONTROLLED ABLATIONS | {dataset_name.upper()} | "
        f"alpha={ALPHA_FIXED:.2f} | device={device}"
    )
    print("=" * 90)

    ablation_results = {}
    raw_runs_by_experiment = {}

    for cfg in ABLATION_CONFIGS:
        experiment_id = cfg["id"]
        print(f"\n--- Running {experiment_id} ---")
        runs = []

        for seed in SEEDS:
            result = run_single_ablation_seed(
                bundle, cfg, seed=seed, device=device
            )
            runs.append(result)

            vm = result["val_metrics"]
            tm = result["test_metrics"]
            print(
                f"Seed {seed:3d} | epoch={result['best_epoch']:3d} | "
                f"threshold={result['threshold']:.2f} | "
                f"params={result['parameter_count']:,} | "
                f"VAL AUROC={vm['AUROC']:.4f}, "
                f"NegPR={vm['PR_AUC_Neg']:.4f}, "
                f"MacroF1={vm['Macro_F1']:.4f} | "
                f"TEST AUROC={tm['AUROC']:.4f}, "
                f"NegPR={tm['PR_AUC_Neg']:.4f}, "
                f"MacroF1={tm['Macro_F1']:.4f}, "
                f"NegF1={tm['Binary_F1_Neg']:.4f}, "
                f"RMSE={tm['RMSE']:.4f}, MAE={tm['MAE']:.4f}"
            )

        val_summary, test_summary = summarize_runs(runs)
        raw_runs_by_experiment[experiment_id] = runs

        clean_runs = []
        for run in runs:
            clean_runs.append({
                key: value for key, value in run.items()
                if key not in ("val_prob", "test_prob")
            })

        ablation_results[experiment_id] = {
            "config": copy.deepcopy(cfg),
            "parameter_count_per_seed": [
                run["parameter_count"] for run in runs
            ],
            "val_summary": val_summary,
            "test_summary": test_summary,
            "runs": clean_runs,
        }

    print("\n" + "=" * 112)
    print(f"CONSOLIDATED FIVE-SEED RESULTS: {dataset_name.upper()}")
    print("=" * 112)
    print(
        f"{'Experiment':18s} | {'Params':>10s} | {'Val AUROC':>15s} | "
        f"{'Test AUROC':>15s} | {'Test Neg-PR':>15s} | "
        f"{'Test Macro-F1':>15s} | {'Test Neg-F1':>15s} | {'Test RMSE':>15s}"
    )
    print("-" * 112)

    for cfg in ABLATION_CONFIGS:
        exp_id = cfg["id"]
        result = ablation_results[exp_id]
        vs = result["val_summary"]
        ts = result["test_summary"]
        params = int(np.mean(result["parameter_count_per_seed"]))

        def fmt(metric):
            mean, std = ts[metric]
            if not np.isfinite(mean):
                return "N/A"
            return f"{mean:.4f}±{std:.4f}"

        print(
            f"{exp_id:18s} | {params:10,d} | "
            f"{vs['AUROC'][0]:.4f}±{vs['AUROC'][1]:.4f} | "
            f"{fmt('AUROC'):>15s} | {fmt('PR_AUC_Neg'):>15s} | "
            f"{fmt('Macro_F1'):>15s} | {fmt('Binary_F1_Neg'):>15s} | "
            f"{fmt('RMSE'):>15s}"
        )

    print("=" * 112)

    diagnostic_result = run_generalization_gap_diagnostic(
        dataset_name,
        bundle,
        raw_runs_by_experiment["C_Full_Fusion"],
    )

    output_path = os.path.join(
        RESULTS_DIR, f"{dataset_name}_m5_ablations.pt"
    )
    torch.save(
        {
            "dataset": dataset_name,
            "alpha_fixed": ALPHA_FIXED,
            "seeds": SEEDS,
            "training_config": {
                "epochs": EPOCHS,
                "batch_size": BATCH_SIZE,
                "hidden_dim": HIDDEN_DIM,
                "dropout": DROPOUT,
                "learning_rate": LEARNING_RATE,
                "weight_decay": WEIGHT_DECAY,
                "regression_coefficient": REGRESSION_COEFFICIENT,
            },
            "ablations": ablation_results,
            "full_fusion_ensemble_diagnostic": diagnostic_result,
        },
        output_path,
    )
    print(f"\nSaved M5 results -> {output_path}")
    print("Existing *_m4_results.pt files were not modified.\n")


if __name__ == "__main__":
    for dataset in DATASETS:
        run_milestone5_ablations(dataset)
