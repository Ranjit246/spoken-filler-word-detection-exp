"""Baseline classifiers on frozen Whisper-Tiny encoder features.

Two classifiers x two pooling strategies = four numbers:
  - logistic regression on mean_full
  - logistic regression on mean_masked
  - 2-layer MLP        on mean_full
  - 2-layer MLP        on mean_masked

For each combination we report metrics on:
  - val               (selection set)
  - test (full)       (in-speaker; same speakers as train -> optimistic)
  - test (UUID-disjoint slice)  (out-of-speaker; honest)

Goal: a fast number to beat with the smart-turn-style head.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

FEATURES_DIR = "/Users/ranjit/Home/filler-research/asr-filler-exp/distilhubert-train-exp/baseline/features"
RESULTS_PATH = "/Users/ranjit/Home/filler-research/asr-filler-exp/distilhubert-train-exp/baseline/baseline_results.json"


def load_split(name: str) -> dict:
    path = os.path.join(FEATURES_DIR, f"{name}.npz")
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def metrics(y_true, prob, threshold: float = 0.5) -> dict:
    pred = (prob >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "f1": float(f1_score(y_true, pred)),
        "auc": float(roc_auc_score(y_true, prob)) if len(np.unique(y_true)) > 1 else float("nan"),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    }


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 128, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_mlp(
    X_train, y_train, X_val, y_val,
    *, device: str, hidden: int = 128, dropout: float = 0.3,
    lr: float = 1e-3, batch_size: int = 256, max_epochs: int = 50, patience: int = 5,
):
    torch.manual_seed(0)
    model = MLP(X_train.shape[1], hidden=hidden, dropout=dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()

    Xt = torch.from_numpy(X_train).float().to(device)
    yt = torch.from_numpy(y_train).float().to(device)
    Xv = torch.from_numpy(X_val).float().to(device)
    yv_np = y_val.astype(np.int64)

    n = Xt.shape[0]
    best_auc = -1.0
    best_state = None
    epochs_since_best = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(n, device=device)
        epoch_loss = 0.0
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            logits = model(Xt[idx])
            loss = loss_fn(logits, yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            epoch_loss += float(loss.item()) * idx.numel()
        epoch_loss /= n

        model.eval()
        with torch.inference_mode():
            val_prob = torch.sigmoid(model(Xv)).detach().cpu().numpy()
        val_auc = roc_auc_score(yv_np, val_prob) if len(np.unique(yv_np)) > 1 else float("nan")

        improved = val_auc > best_auc
        if improved:
            best_auc = val_auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_since_best = 0
        else:
            epochs_since_best += 1

        if epoch == 1 or epoch % 5 == 0 or improved:
            print(f"    epoch {epoch:3d}  loss={epoch_loss:.4f}  val_auc={val_auc:.4f}  best={best_auc:.4f}")

        if epochs_since_best >= patience:
            print(f"    early stop at epoch {epoch} (no improvement for {patience} epochs)")
            break

    model.load_state_dict(best_state)
    return model


def predict_mlp(model, X, device: str) -> np.ndarray:
    model.eval()
    with torch.inference_mode():
        return torch.sigmoid(model(torch.from_numpy(X).float().to(device))).detach().cpu().numpy()


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pools", nargs="+", default=["mean_full", "mean_masked"])
    args = ap.parse_args()

    device = pick_device()
    print(f"device = {device}")

    print("loading features...")
    train = load_split("train")
    val = load_split("val")
    test = load_split("test")
    print(f"  train: {len(train['labels'])} rows")
    print(f"  val:   {len(val['labels'])} rows")
    print(f"  test:  {len(test['labels'])} rows")

    train_uuids = set(train["uuids"].tolist())
    test_uuid_disjoint_mask = np.array([u not in train_uuids for u in test["uuids"]], dtype=bool)
    n_disjoint = int(test_uuid_disjoint_mask.sum())
    print(
        f"  test uuid-disjoint from train: {n_disjoint} rows "
        f"({n_disjoint / len(test_uuid_disjoint_mask) * 100:.1f}% of test)"
    )

    all_results = []

    for pool in args.pools:
        print(f"\n{'=' * 70}")
        print(f"Pool: {pool}")
        print("=" * 70)

        X_tr_raw = train[pool]
        X_va_raw = val[pool]
        X_te_raw = test[pool]
        y_tr = train["labels"].astype(np.int64)
        y_va = val["labels"].astype(np.int64)
        y_te = test["labels"].astype(np.int64)

        scaler = StandardScaler().fit(X_tr_raw)
        X_tr = scaler.transform(X_tr_raw).astype(np.float32)
        X_va = scaler.transform(X_va_raw).astype(np.float32)
        X_te = scaler.transform(X_te_raw).astype(np.float32)

        # --- Logistic Regression ---
        print("\n[LR] fitting...")
        t0 = time.perf_counter()
        lr = LogisticRegression(max_iter=2000, C=1.0, n_jobs=-1)
        lr.fit(X_tr, y_tr)
        print(f"[LR] fit done in {time.perf_counter() - t0:.1f}s")

        lr_val = lr.predict_proba(X_va)[:, 1]
        lr_test = lr.predict_proba(X_te)[:, 1]
        lr_test_disjoint = lr_test[test_uuid_disjoint_mask]
        y_te_disjoint = y_te[test_uuid_disjoint_mask]

        lr_results = {
            "model": "logreg",
            "pool": pool,
            "val": metrics(y_va, lr_val),
            "test_full": metrics(y_te, lr_test),
            "test_uuid_disjoint": metrics(y_te_disjoint, lr_test_disjoint),
        }
        all_results.append(lr_results)
        for split_name in ("val", "test_full", "test_uuid_disjoint"):
            m = lr_results[split_name]
            print(
                f"  LR {split_name:20s}  n={m['n']:5d}  "
                f"acc={m['accuracy']:.4f}  f1={m['f1']:.4f}  auc={m['auc']:.4f}  "
                f"(tn={m['tn']} fp={m['fp']} fn={m['fn']} tp={m['tp']})"
            )

        # --- MLP ---
        print("\n[MLP] training...")
        t0 = time.perf_counter()
        mlp = train_mlp(X_tr, y_tr, X_va, y_va, device=device)
        print(f"[MLP] training done in {time.perf_counter() - t0:.1f}s")

        mlp_val = predict_mlp(mlp, X_va, device)
        mlp_test = predict_mlp(mlp, X_te, device)
        mlp_test_disjoint = mlp_test[test_uuid_disjoint_mask]

        mlp_results = {
            "model": "mlp",
            "pool": pool,
            "val": metrics(y_va, mlp_val),
            "test_full": metrics(y_te, mlp_test),
            "test_uuid_disjoint": metrics(y_te_disjoint, mlp_test_disjoint),
        }
        all_results.append(mlp_results)
        for split_name in ("val", "test_full", "test_uuid_disjoint"):
            m = mlp_results[split_name]
            print(
                f"  MLP {split_name:20s} n={m['n']:5d}  "
                f"acc={m['accuracy']:.4f}  f1={m['f1']:.4f}  auc={m['auc']:.4f}  "
                f"(tn={m['tn']} fp={m['fp']} fn={m['fn']} tp={m['tp']})"
            )

    print("\n" + "=" * 70)
    print("Summary (test_uuid_disjoint AUC is the honest number to beat)")
    print("=" * 70)
    print(f"{'model':<8} {'pool':<14} {'val AUC':>8} {'test AUC':>10} {'disjoint AUC':>13}")
    for r in all_results:
        print(
            f"{r['model']:<8} {r['pool']:<14} "
            f"{r['val']['auc']:>8.4f} "
            f"{r['test_full']['auc']:>10.4f} "
            f"{r['test_uuid_disjoint']['auc']:>13.4f}"
        )

    with open(RESULTS_PATH, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nwrote {RESULTS_PATH}")


if __name__ == "__main__":
    main()
