"""Retrain the B4 baseline (2-layer MLP on mean_masked frozen features) and
persist everything needed for prediction.

B4 was the winner of baseline_eval.py:
  val AUC 0.9014  test AUC 0.8976  uuid-disjoint AUC 0.9097

This script re-fits the same pipeline (StandardScaler + MLP) using the
cached features at ../baseline/features/{train,val,test}.npz, then saves:

  model/scaler.npz   - sklearn StandardScaler mean_ and scale_ as numpy arrays
  model/mlp.pt       - torch state_dict for the 2-layer MLP
  model/config.json  - hyperparameters and feature shape
  model/metrics.json - val/test/disjoint AUCs from this re-run
"""

from __future__ import annotations

import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

FEATURES_DIR = "/Users/ranjit/Home/filler-research/asr-filler-exp/distilhubert-train-exp/baseline/features"
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model")

POOL_KEY = "mean_masked"
HIDDEN = 128
DROPOUT = 0.3
LR = 1e-3
WEIGHT_DECAY = 1e-4
BATCH_SIZE = 256
MAX_EPOCHS = 50
PATIENCE = 5
SEED = 0


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = HIDDEN, dropout: float = DROPOUT):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def load_split(name: str) -> dict:
    path = os.path.join(FEATURES_DIR, f"{name}.npz")
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def metrics(y_true, prob, threshold=0.5) -> dict:
    pred = (prob >= threshold).astype(np.int64)
    if len(np.unique(y_true)) > 1:
        auc = float(roc_auc_score(y_true, prob))
    else:
        auc = float("nan")
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "f1": float(f1_score(y_true, pred)),
        "auc": auc,
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    }


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    device = pick_device()
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    print(f"device = {device}")
    print(f"pool   = {POOL_KEY}")
    print("loading features...")
    train = load_split("train")
    val = load_split("val")
    test = load_split("test")

    X_tr_raw = train[POOL_KEY]
    X_va_raw = val[POOL_KEY]
    X_te_raw = test[POOL_KEY]
    y_tr = train["labels"].astype(np.int64)
    y_va = val["labels"].astype(np.int64)
    y_te = test["labels"].astype(np.int64)
    in_dim = X_tr_raw.shape[1]
    print(f"  train: {len(y_tr)} rows, feature dim {in_dim}")
    print(f"  val:   {len(y_va)} rows")
    print(f"  test:  {len(y_te)} rows")

    scaler = StandardScaler().fit(X_tr_raw)
    X_tr = scaler.transform(X_tr_raw).astype(np.float32)
    X_va = scaler.transform(X_va_raw).astype(np.float32)
    X_te = scaler.transform(X_te_raw).astype(np.float32)

    Xt = torch.from_numpy(X_tr).float().to(device)
    yt = torch.from_numpy(y_tr).float().to(device)
    Xv = torch.from_numpy(X_va).float().to(device)
    Xte = torch.from_numpy(X_te).float().to(device)

    model = MLP(in_dim=in_dim, hidden=HIDDEN, dropout=DROPOUT).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    loss_fn = nn.BCEWithLogitsLoss()

    best_auc = -1.0
    best_state = None
    epochs_since_best = 0
    t0 = time.perf_counter()

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        perm = torch.randperm(Xt.shape[0], device=device)
        epoch_loss = 0.0
        for i in range(0, Xt.shape[0], BATCH_SIZE):
            idx = perm[i : i + BATCH_SIZE]
            logits = model(Xt[idx])
            loss = loss_fn(logits, yt[idx])
            optim.zero_grad()
            loss.backward()
            optim.step()
            epoch_loss += float(loss.item()) * idx.numel()
        epoch_loss /= Xt.shape[0]

        model.eval()
        with torch.inference_mode():
            val_prob = torch.sigmoid(model(Xv)).cpu().numpy()
        val_auc = roc_auc_score(y_va, val_prob)
        improved = val_auc > best_auc
        marker = "  *" if improved else ""
        print(
            f"epoch {epoch:3d}  loss={epoch_loss:.4f}  val_auc={val_auc:.4f}  "
            f"best={max(best_auc, val_auc):.4f}{marker}"
        )
        if improved:
            best_auc = val_auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_since_best = 0
        else:
            epochs_since_best += 1
        if epochs_since_best >= PATIENCE:
            print(f"early stop at epoch {epoch}")
            break

    model.load_state_dict(best_state)
    print(f"\ntraining done in {time.perf_counter() - t0:.1f}s; best val AUC = {best_auc:.4f}")

    # Final evaluation on val, test_full, and test_uuid_disjoint
    model.eval()
    with torch.inference_mode():
        val_prob = torch.sigmoid(model(Xv)).cpu().numpy()
        test_prob = torch.sigmoid(model(Xte)).cpu().numpy()

    train_uuids = set(train["uuids"].tolist())
    disjoint_mask = np.array([u not in train_uuids for u in test["uuids"]], dtype=bool)

    summary = {
        "val": metrics(y_va, val_prob),
        "test_full": metrics(y_te, test_prob),
        "test_uuid_disjoint": metrics(y_te[disjoint_mask], test_prob[disjoint_mask]),
        "reference_from_baseline_eval": {
            "val_auc": 0.9014, "test_auc": 0.8976, "uuid_disjoint_auc": 0.9097,
        },
    }
    for name, m in summary.items():
        if name == "reference_from_baseline_eval":
            continue
        print(
            f"  {name:24s} n={m['n']:5d}  acc={m['accuracy']:.4f}  "
            f"f1={m['f1']:.4f}  auc={m['auc']:.4f}  "
            f"(tn={m['tn']} fp={m['fp']} fn={m['fn']} tp={m['tp']})"
        )

    # Persist artifacts
    np.savez(
        os.path.join(MODEL_DIR, "scaler.npz"),
        mean=scaler.mean_.astype(np.float32),
        scale=scaler.scale_.astype(np.float32),
    )
    torch.save(model.state_dict(), os.path.join(MODEL_DIR, "mlp.pt"))
    config = {
        "in_dim": int(in_dim),
        "hidden": HIDDEN,
        "dropout": DROPOUT,
        "pool": POOL_KEY,
        "encoder": "openai-whisper tiny (frozen, 30s native context)",
        "encoder_frames_per_sec": 50,
        "decision_threshold": 0.5,
        "label_meaning": {"0": "non-filler", "1": "filler"},
    }
    with open(os.path.join(MODEL_DIR, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    with open(os.path.join(MODEL_DIR, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nartifacts written to {MODEL_DIR}/")
    for fn in sorted(os.listdir(MODEL_DIR)):
        print(f"  {fn}")


if __name__ == "__main__":
    main()
