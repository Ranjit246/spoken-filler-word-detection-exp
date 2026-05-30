"""Smart-turn-style head trained on cached full-window encoder features.

Setup:
    Encoder         frozen, native 30s context  (features come from
                    precompute_full_window.py, no positional-embedding slice)
    Pool            learned attention pool over the first 60 encoder frames,
                    masked to each clip's valid_frames (so padded silence
                    doesn't get attention mass) -- same masking trick we used
                    in train.py.
    Classifier      smart-turn head: 384 -> 256 -> LN -> GELU -> Dropout(0.1)
                    -> 64 -> GELU -> 1
    Loss            BCEWithLogits + per-batch dynamic pos_weight (smart-turn).
    Selection       best val AUC across epochs.

The goal: isolate the effect of the smart-turn head ON TOP OF the encoder
features the baseline already used. If this beats the baseline (val AUC
0.9014, test AUC 0.8976, disjoint AUC 0.9097) the head was the right idea
and the positional-embedding slice was the culprit. If it doesn't, the
smart-turn architecture isn't a win for this task.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

FEATURES_DIR = "/Users/ranjit/Home/filler-research/whisper-tiny-exp/train-exp/features_full"
OUT_DIR = "/Users/ranjit/Home/filler-research/whisper-tiny-exp/train-exp/runs"


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


class CachedFeatureDataset(Dataset):
    """Loads one split's (.npz) precomputed features into memory."""

    def __init__(self, split: str):
        path = os.path.join(FEATURES_DIR, f"{split}.npz")
        with np.load(path, allow_pickle=False) as z:
            self.features = z["features"].astype(np.float32)  # (N, T, 384)
            self.labels = z["labels"].astype(np.int64)
            self.valid_frames = z["valid_frames"].astype(np.int64)
            self.uuids = z["uuids"]
            self.aug_tags = z["aug_tags"]
            self.paths = z["paths"]
        self.split = split

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        return {
            "features": torch.from_numpy(self.features[idx]),     # (T, 384)
            "label": float(self.labels[idx]),
            "valid_frames": int(self.valid_frames[idx]),
            "idx": idx,
        }


def collate(batch):
    return {
        "features": torch.stack([b["features"] for b in batch]),
        "label": torch.tensor([b["label"] for b in batch], dtype=torch.float32),
        "valid_frames": torch.tensor([b["valid_frames"] for b in batch], dtype=torch.long),
        "idx": torch.tensor([b["idx"] for b in batch], dtype=torch.long),
    }


# ---------------------------------------------------------------------------
# Head (smart-turn architecture, encoder-free)
# ---------------------------------------------------------------------------


class FillerHead(nn.Module):
    def __init__(self, d_model: int = 384, dropout: float = 0.1):
        super().__init__()
        self.pool_attention = nn.Sequential(
            nn.Linear(d_model, 256),
            nn.Tanh(),
            nn.Linear(256, 1),
        )
        self.classifier = nn.Sequential(
            nn.Linear(d_model, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        for mod in list(self.pool_attention) + list(self.classifier):
            if isinstance(mod, nn.Linear):
                mod.weight.data.normal_(mean=0.0, std=0.1)
                if mod.bias is not None:
                    mod.bias.data.zero_()

    def forward(
        self,
        features: torch.Tensor,
        labels: torch.Tensor | None = None,
        valid_frames: torch.Tensor | None = None,
    ) -> dict:
        B, T, _ = features.shape
        att = self.pool_attention(features)  # (B, T, 1)
        if valid_frames is not None:
            idx = torch.arange(T, device=features.device).unsqueeze(0)
            keep = idx < valid_frames.unsqueeze(1)
            att = att.masked_fill(~keep.unsqueeze(-1), float("-inf"))
        att_w = F.softmax(att, dim=1)
        pooled = (features * att_w).sum(dim=1)  # (B, 384)
        logits = self.classifier(pooled).squeeze(-1)

        out = {"logits": logits}
        if labels is not None:
            pos = (labels > 0.5).sum().clamp(min=1)
            neg = (labels < 0.5).sum().clamp(min=1)
            pos_weight = (neg.float() / pos.float()).clamp(0.1, 10.0)
            out["loss"] = F.binary_cross_entropy_with_logits(
                logits, labels.float(), pos_weight=pos_weight
            )
        return out


# ---------------------------------------------------------------------------
# Train / eval
# ---------------------------------------------------------------------------


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def evaluate(model, loader, device):
    model.eval()
    probs, labels, idxs = [], [], []
    with torch.inference_mode():
        for batch in loader:
            out = model(
                features=batch["features"].to(device),
                valid_frames=batch["valid_frames"].to(device),
            )
            probs.append(torch.sigmoid(out["logits"]).float().cpu().numpy())
            labels.append(batch["label"].numpy())
            idxs.append(batch["idx"].numpy())
    return (
        np.concatenate(probs),
        np.concatenate(labels).astype(np.int64),
        np.concatenate(idxs),
    )


def metric_block(probs, labels, threshold=0.5):
    pred = (probs >= threshold).astype(np.int64)
    if len(np.unique(labels)) > 1:
        auc = float(roc_auc_score(labels, probs))
    else:
        auc = float("nan")
    tn, fp, fn, tp = confusion_matrix(labels, pred, labels=[0, 1]).ravel()
    return {
        "n": int(len(labels)),
        "accuracy": float(accuracy_score(labels, pred)),
        "f1": float(f1_score(labels, pred)),
        "auc": auc,
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    }


def fmt(name, m):
    return (
        f"  {name:24s} n={m['n']:5d}  "
        f"acc={m['accuracy']:.4f}  f1={m['f1']:.4f}  auc={m['auc']:.4f}  "
        f"(tn={m['tn']} fp={m['fp']} fn={m['fn']} tp={m['tp']})"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-ratio", type=float, default=0.1)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--patience", type=int, default=5)
    args = ap.parse_args()

    run_name = args.run_name or time.strftime("head_only_%Y%m%d_%H%M%S")
    run_dir = os.path.join(OUT_DIR, run_name)
    os.makedirs(run_dir, exist_ok=True)
    print(f"run_dir = {run_dir}")

    device = pick_device()
    print(f"device = {device}")
    torch.manual_seed(0)

    print("loading cached features...")
    train_ds = CachedFeatureDataset("train")
    val_ds = CachedFeatureDataset("val")
    test_ds = CachedFeatureDataset("test")
    print(f"  train: {len(train_ds)}  features shape={train_ds.features.shape}")
    print(f"  val:   {len(val_ds)}")
    print(f"  test:  {len(test_ds)}")

    common = dict(batch_size=args.batch_size, collate_fn=collate, num_workers=0)
    train_loader = DataLoader(train_ds, shuffle=True, **common)
    val_loader = DataLoader(val_ds, shuffle=False, **common)
    test_loader = DataLoader(test_ds, shuffle=False, **common)

    d_model = train_ds.features.shape[-1]
    model = FillerHead(d_model=d_model, dropout=args.dropout).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"head params = {n_params:,}")

    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = args.epochs * len(train_loader)
    warmup_steps = max(1, int(total_steps * args.warmup_ratio))

    def lr_lambda(step):
        if step < warmup_steps:
            return step / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optim, lr_lambda)

    best_auc = -1.0
    best_state = None
    epochs_since_best = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.perf_counter()
        running_loss, running_n = 0.0, 0
        for batch in train_loader:
            out = model(
                features=batch["features"].to(device, non_blocking=True),
                labels=batch["label"].to(device, non_blocking=True),
                valid_frames=batch["valid_frames"].to(device, non_blocking=True),
            )
            optim.zero_grad()
            out["loss"].backward()
            optim.step()
            scheduler.step()
            running_loss += float(out["loss"].item()) * batch["label"].shape[0]
            running_n += batch["label"].shape[0]
        train_loss = running_loss / running_n

        val_probs, val_labels, _ = evaluate(model, val_loader, device)
        val_metrics = metric_block(val_probs, val_labels)
        dt = time.perf_counter() - t0
        improved = val_metrics["auc"] > best_auc
        print(
            f"epoch {epoch:3d}  loss={train_loss:.4f}  val_auc={val_metrics['auc']:.4f}  "
            f"val_acc={val_metrics['accuracy']:.4f}  "
            f"best={max(best_auc, val_metrics['auc']):.4f}  "
            f"elapsed={dt:.1f}s{'  *' if improved else ''}"
        )
        history.append({"epoch": epoch, "train_loss": train_loss, "val": val_metrics})
        if improved:
            best_auc = val_metrics["auc"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_since_best = 0
        else:
            epochs_since_best += 1
        if epochs_since_best >= args.patience:
            print(f"early stop at epoch {epoch} (no improvement for {args.patience} epochs)")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    print(f"\nbest val AUC = {best_auc:.4f}")

    # Final eval
    print("\n=== Final evaluation ===")
    val_probs, val_labels, _ = evaluate(model, val_loader, device)
    test_probs, test_labels, test_idx = evaluate(model, test_loader, device)

    train_uuids = set(train_ds.uuids.tolist())
    test_uuids_ordered = test_ds.uuids[test_idx]
    test_aug_ordered = test_ds.aug_tags[test_idx]
    disjoint_mask = np.array([u not in train_uuids for u in test_uuids_ordered], dtype=bool)

    summary = {
        "val": metric_block(val_probs, val_labels),
        "test_full": metric_block(test_probs, test_labels),
        "test_uuid_disjoint": metric_block(test_probs[disjoint_mask], test_labels[disjoint_mask]),
        "per_aug_tag": {},
        "history": history,
        "config": vars(args),
        "baseline_reference": {
            "val_auc": 0.9014, "test_auc": 0.8976, "uuid_disjoint_auc": 0.9097,
            "model": "mlp", "pool": "mean_masked",
        },
        "smart_turn_sliced_reference": {
            "val_auc": 0.8888, "test_auc": 0.8811, "uuid_disjoint_auc": 0.8920,
            "run": "v2_headonly",
        },
    }
    print(fmt("val", summary["val"]))
    print(fmt("test_full", summary["test_full"]))
    print(fmt("test_uuid_disjoint", summary["test_uuid_disjoint"]))

    print("\nStratified test metrics by augmentation tag:")
    tags = np.array(test_aug_ordered)
    for tag in sorted(set(test_aug_ordered)):
        sel = tags == tag
        m = metric_block(test_probs[sel], test_labels[sel])
        summary["per_aug_tag"][str(tag)] = m
        print(fmt(f"test/{tag}", m))

    torch.save({"state_dict": model.state_dict(), "config": vars(args)},
               os.path.join(run_dir, "model.pt"))
    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nsaved -> {run_dir}")


if __name__ == "__main__":
    main()
