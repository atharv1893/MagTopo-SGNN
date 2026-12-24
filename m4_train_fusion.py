#!/usr/bin/env python3
"""Milestone 4: fusion training with causal M2 context and exact M3 TDA."""
import os, random, hashlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (roc_auc_score, average_precision_score, f1_score,
                             accuracy_score, mean_squared_error, mean_absolute_error)

DATA_DIR = "./data_processed"
RESULTS_DIR = "./results"
DATASETS = ["bitcoinalpha", "bitcoinotc"]
SEEDS = [42, 102, 202, 303, 404]
ALPHA_GRID = [0.0, 0.25, 0.5, 1.0, 2.0]
EPOCHS, BATCH_SIZE = 120, 512
HIDDEN_DIM, DROPOUT = 128, 0.3
LEARNING_RATE, WEIGHT_DECAY = 1e-3, 1e-3
REGRESSION_WEIGHT, GRAD_CLIP = 0.5, 2.0


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def edge_hash(edge_index):
    a = edge_index.detach().cpu().numpy()
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def pairwise_auc_loss(logits, labels):
    pos, neg = logits[labels == 1], logits[labels == 0]
    if pos.numel() == 0 or neg.numel() == 0:
        return logits.new_zeros(()), False
    return F.softplus(-(pos[:, None] - neg[None, :])).mean(), True


class MagTopoFusionMLP(nn.Module):
    def __init__(self, spec_dim, tda_dim, hidden_dim=HIDDEN_DIM, dropout=DROPOUT):
        super().__init__()
        self.node_encoder = nn.Sequential(
            nn.Linear(spec_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim), nn.GELU())
        self.tda_encoder = nn.Sequential(
            nn.Linear(tda_dim, hidden_dim // 2), nn.LayerNorm(hidden_dim // 2),
            nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2), nn.GELU())
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 4 + hidden_dim // 2, hidden_dim),
            nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(dropout))
        self.sign_head = nn.Linear(hidden_dim, 1)
        self.rating_head = nn.Linear(hidden_dim, 1)

    def forward(self, x_spec, u, v, x_tda):
        h = self.node_encoder(x_spec)
        hu, hv = h[u], h[v]
        pair = torch.cat([hu, hv, torch.abs(hu - hv), hu * hv], dim=-1)
        topo = self.tda_encoder(x_tda)
        z = self.fusion(torch.cat([pair, topo], dim=-1))
        return self.sign_head(z).squeeze(-1), torch.tanh(self.rating_head(z)).squeeze(-1)


def best_threshold(y, p):
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.05, 0.95, 91):
        score = f1_score(y, (p >= t).astype(np.int64),
                         average="macro", zero_division=0)
        if score > best_f1:
            best_t, best_f1 = float(t), float(score)
    return best_t


def metrics8(y, p, y_rating, p_rating, threshold):
    pred = (p >= threshold).astype(np.int64)
    y_neg, p_neg, pred_neg = 1-y, 1-p, 1-pred
    y_original, p_original = y_rating * 10.0, p_rating * 10.0
    return {
        "AUROC": float(roc_auc_score(y, p)),
        "PR_AUC_Neg": float(average_precision_score(y_neg, p_neg)),
        "Macro_F1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "Micro_F1": float(f1_score(y, pred, average="micro", zero_division=0)),
        "Binary_F1_Neg": float(f1_score(y_neg, pred_neg, pos_label=1, zero_division=0)),
        "Accuracy": float(accuracy_score(y, pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_original, p_original))),
        "MAE": float(mean_absolute_error(y_original, p_original)),
    }


def load_bundle(dataset, device):
    paths = {k: os.path.join(DATA_DIR, f"{dataset}_{suffix}.pt") for k, suffix in {
        "m1": "m1_splits", "m2": "m2_causal_magnetic", "m3": "m3_exact_tda"}.items()}
    for p in paths.values():
        if not os.path.isfile(p):
            raise FileNotFoundError(p)
    m1 = torch.load(paths["m1"], map_location="cpu", weights_only=False)
    m2 = torch.load(paths["m2"], map_location="cpu", weights_only=False)
    m3 = torch.load(paths["m3"], map_location="cpu", weights_only=False)

    for k in ["edge_index", "edge_weight", "timestamps", "train_mask",
              "val_mask", "test_mask", "num_nodes"]:
        if k not in m1: raise KeyError(f"M1 missing {k}")
    for k in ["train_sup_mask", "spec_context_mask", "joint_embedding", "edge_index_sha256"]:
        if k not in m2: raise KeyError(f"M2 missing {k}")
    if "tda_features" not in m3: raise KeyError("M3 missing tda_features")

    ei, ew, ts = m1["edge_index"].long(), m1["edge_weight"].float(), m1["timestamps"]
    tr, va, te = m1["train_mask"].bool(), m1["val_mask"].bool(), m1["test_mask"].bool()
    sup, ctx = m2["train_sup_mask"].bool(), m2["spec_context_mask"].bool()
    E, N = ei.shape[1], int(m1["num_nodes"])

    for name, mask in [("train", tr), ("val", va), ("test", te), ("supervised", sup), ("context", ctx)]:
        if mask.numel() != E: raise ValueError(f"{name} mask length != event count")
    if ew.numel() != E or ts.numel() != E: raise ValueError("M1 event arrays mismatch")
    if torch.any(tr & va) or torch.any(tr & te) or torch.any(va & te):
        raise AssertionError("M1 split masks overlap")
    if torch.any(sup & ~tr) or torch.any(ctx & ~tr) or torch.any(sup & ctx):
        raise AssertionError("M2 masks invalid or overlapping")
    if not torch.equal(sup | ctx, tr):
        raise AssertionError("M2 context and supervised masks must partition M1 train")
    if ts[ctx].max() >= ts[sup].min():
        raise AssertionError("M2 spectral context must precede supervised train")
    if ts[tr].max() >= ts[va].min() or ts[va].max() >= ts[te].min():
        raise AssertionError("M1 train/val/test are not strictly chronological")
    if m2["edge_index_sha256"] != edge_hash(ei):
        raise AssertionError("M2 edge ordering fingerprint does not match M1")

    y = m1["y_binary"].long() if "y_binary" in m1 else (ew > 0).long()
    yr = m1["y_reg"].float() if "y_reg" in m1 else ew / 10.0
    xs, xt = m2["joint_embedding"].float(), m3["tda_features"].float()
    if xs.shape != (N, 97): raise ValueError(f"Expected spectral shape {(N,97)}, got {tuple(xs.shape)}")
    if xt.shape != (E, 66): raise ValueError(f"Expected TDA shape {(E,66)}, got {tuple(xt.shape)}")
    if y.numel() != E or yr.numel() != E: raise ValueError("Target length mismatch")
    if not torch.isfinite(xs).all() or not torch.isfinite(xt).all() or not torch.isfinite(yr).all():
        raise ValueError("NaN/Inf found in input features or targets")
    if not sup.any() or not va.any() or not te.any():
        raise ValueError("Supervised train, validation, and test must be nonempty")

    # Fit TDA scaling on supervised TRAIN events only.
    mean = xt[sup].mean(0, keepdim=True)
    std = xt[sup].std(0, unbiased=False, keepdim=True).clamp(min=1e-6)
    xt = (xt - mean) / std

    print(f"[Audit] {dataset}: events={E:,}, nodes={N:,}, context={ctx.sum().item():,}, "
          f"supervised={sup.sum().item():,}, val={va.sum().item():,}, test={te.sum().item():,}")
    print("[Audit] chronological masks, event ordering hash, feature dimensions: PASS")
    return {
        "u": ei[0].to(device), "v": ei[1].to(device),
        "y": y.to(device), "yr": yr.to(device),
        "train": sup.to(device), "val": va.to(device), "test": te.to(device),
        "xs": xs.to(device), "xt": xt.to(device),
    }


def train_one(bundle, alpha, seed, device):
    set_seed(seed)
    model = MagTopoFusionMLP(bundle["xs"].shape[1], bundle["xt"].shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    ti, vi, xi = (torch.where(bundle[k])[0] for k in ("train", "val", "test"))
    ytrain = bundle["y"][ti]
    npos, nneg = (ytrain == 1).sum().item(), (ytrain == 0).sum().item()
    if not npos or not nneg: raise ValueError("Supervised train must contain both sign classes")
    # y=1 is the majority positive-rating class; weight <1 balances its aggregate BCE term.
    pos_weight = torch.tensor([nneg / npos], device=device, dtype=torch.float32)

    best_combo, best_state, best_t, best_epoch = -float("inf"), None, 0.5, -1
    total_batches = active_batches = 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        perm = ti[torch.randperm(len(ti), device=device)]
        for start in range(0, len(perm), BATCH_SIZE):
            b = perm[start:start+BATCH_SIZE]
            opt.zero_grad(set_to_none=True)
            logits, rating = model(bundle["xs"], bundle["u"][b], bundle["v"][b], bundle["xt"][b])
            yb, yrb = bundle["y"][b].float(), bundle["yr"][b]
            bce = F.binary_cross_entropy_with_logits(logits, yb, pos_weight=pos_weight)
            auc, active = pairwise_auc_loss(logits, bundle["y"][b])
            reg = F.smooth_l1_loss(rating, yrb)
            total_batches += 1
            active_batches += int(active)
            loss = bce + alpha * auc + REGRESSION_WEIGHT * reg
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()
        sched.step()

        # Checkpoint selection and threshold tuning use validation only.
        model.eval()
        with torch.no_grad():
            vl, _ = model(bundle["xs"], bundle["u"][vi], bundle["v"][vi], bundle["xt"][vi])
            vp = torch.sigmoid(vl).cpu().numpy()
            vy = bundle["y"][vi].cpu().numpy()
            if np.unique(vy).size != 2: raise ValueError("Validation must contain both classes")
            aucv = roc_auc_score(vy, vp)
            prav = average_precision_score(1-vy, 1-vp)
            combo = 0.5 * (aucv + prav)
            if combo > best_combo:
                best_combo = float(combo)
                best_t = best_threshold(vy, vp)
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_epoch = epoch

    if best_state is None: raise RuntimeError("No best validation checkpoint")
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    with torch.no_grad():
        vl, vr = model(bundle["xs"], bundle["u"][vi], bundle["v"][vi], bundle["xt"][vi])
        val_metrics = metrics8(bundle["y"][vi].cpu().numpy(), torch.sigmoid(vl).cpu().numpy(),
                               bundle["yr"][vi].cpu().numpy(), vr.cpu().numpy(), best_t)
        tl, trating = model(bundle["xs"], bundle["u"][xi], bundle["v"][xi], bundle["xt"][xi])
        test_metrics = metrics8(bundle["y"][xi].cpu().numpy(), torch.sigmoid(tl).cpu().numpy(),
                                bundle["yr"][xi].cpu().numpy(), trating.cpu().numpy(), best_t)
    return {
        "validation_metrics": val_metrics, "test_metrics": test_metrics,
        "threshold": float(best_t), "best_epoch": int(best_epoch),
        "validation_combo": float(best_combo),
        "active_auc_batch_ratio": active_batches / max(1, total_batches),
    }


def run_m4(dataset):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle = load_bundle(dataset, device)
    print("="*76, f"\nM4 FUSION: {dataset.upper()} | device={device}")
    print(f"Supervised train={bundle['train'].sum().item()} | val={bundle['val'].sum().item()} "
          f"| test={bundle['test'].sum().item()}\n" + "="*76)

    alpha_records, best_alpha, best_combo = [], None, -float("inf")
    # Alpha is selected on validation using the first predeclared seed.
    for alpha in ALPHA_GRID:
        result = train_one(bundle, alpha, SEEDS[0], device)
        vm = result["validation_metrics"]
        combo = 0.5 * (vm["AUROC"] + vm["PR_AUC_Neg"])
        alpha_records.append({"alpha": alpha, **result})
        print(f"[Val alpha={alpha:.2f}] AUROC={vm['AUROC']:.4f} "
              f"Neg-PR-AUC={vm['PR_AUC_Neg']:.4f} Macro-F1={vm['Macro_F1']:.4f} "
              f"both-class batches={100*result['active_auc_batch_ratio']:.1f}%")
        if combo > best_combo:
            best_combo, best_alpha = combo, float(alpha)

    print(f"Selected alpha_auc={best_alpha:.2f} using validation only.")
    seed_results = []
    for seed in SEEDS:
        result = train_one(bundle, best_alpha, seed, device)
        seed_results.append({"seed": seed, **result})
        tm = result["test_metrics"]
        print(f"Seed {seed}: threshold={result['threshold']:.2f}, epoch={result['best_epoch']}, "
              f"AUROC={tm['AUROC']:.4f}, Neg-PR-AUC={tm['PR_AUC_Neg']:.4f}, "
              f"Macro-F1={tm['Macro_F1']:.4f}, RMSE={tm['RMSE']:.4f}")

    metric_names = ["AUROC", "PR_AUC_Neg", "Macro_F1", "Micro_F1",
                    "Binary_F1_Neg", "Accuracy", "RMSE", "MAE"]
    summary = {}
    print("\n" + "="*76 + f"\nFINAL 5-SEED TEST RESULTS: {dataset.upper()}\n" + "="*76)
    for name in metric_names:
        values = np.asarray([r["test_metrics"][name] for r in seed_results], dtype=np.float64)
        summary[name] = {"mean": float(values.mean()), "std": float(values.std(ddof=0))}
        print(f"{name:18s}: {values.mean():.4f} ± {values.std(ddof=0):.4f}")
    out = os.path.join(RESULTS_DIR, f"{dataset}_m4_results.pt")
    torch.save({
        "dataset": dataset, "best_alpha_auc": best_alpha,
        "alpha_grid_validation_runs": alpha_records,
        "seeds": SEEDS, "seed_results": seed_results, "summary": summary,
        "protocol": {
            "m1_split": "original_chronological_70_15_15",
            "m2": "early_training_context_only",
            "supervised_training": "m2_train_sup_mask",
            "alpha_and_threshold_selection": "validation_only",
            "test_used_for_selection": False,
        },
    }, out)
    print(f"Saved: {out}\n")


if __name__ == "__main__":
    for dataset in DATASETS:
        run_m4(dataset)
