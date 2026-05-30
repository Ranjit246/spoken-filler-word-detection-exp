"""Smart-turn-style filler classifier fine-tuning.

Architecture (ported from smart-turn/train.py:63-133):
  Whisper-Tiny encoder (max_source_positions shrunk to fit a 2s window)
  -> learned attention pool (masked over the audio's valid frames)
  -> 3-layer MLP head (384 -> 256 -> 64 -> 1)
  -> BCEWithLogitsLoss with per-batch dynamic pos_weight

Training: two phases.
  Phase 1 -- encoder frozen, head only (warm up the head).
  Phase 2 -- unfreeze the last N encoder blocks + final layer_norm
             + embed_positions, train all at a lower LR.

The baseline to beat (frozen-encoder MLP on masked-mean-pooled features):
    val AUC = 0.9014  test AUC = 0.8976  uuid-disjoint AUC = 0.9097
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
from typing import Optional

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset
from transformers import WhisperFeatureExtractor, WhisperModel

DATASET_DIR = "/Users/ranjit/Home/filler-research/whisper-tiny-exp/train-exp/dataset"
OUT_DIR = "/Users/ranjit/Home/filler-research/whisper-tiny-exp/train-exp/runs"
UUID_RE = re.compile(r"^([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})_")
AUG_RE = re.compile(r"_(orig|aug\d_\w+)\.wav$")


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def csv_to_disk_path(csv_path: str) -> str:
    folder, fname = csv_path.split("/", 1)
    return os.path.join(DATASET_DIR, folder.replace("_mel", ""), fname)


def uuid_from_path(p: str) -> str:
    m = UUID_RE.match(os.path.basename(p))
    if not m:
        raise ValueError(f"could not extract UUID from {p!r}")
    return m.group(1)


def aug_tag_from_path(p: str) -> str:
    m = AUG_RE.search(os.path.basename(p))
    return m.group(1) if m else "unknown"


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


class FillerDataset(Dataset):
    """CSV-driven: each item produces (input_features, label, valid_frames).

    Audio is read with soundfile (~0.2 ms/file vs ~50 ms for ffmpeg) and
    converted to a log-mel spectrogram by WhisperFeatureExtractor, which
    pads/trims to exactly ``window_samples`` and normalises.
    """

    def __init__(
        self,
        csv_path: str,
        feature_extractor: WhisperFeatureExtractor,
        window_s: float,
        encoder_frames_per_sec: int = 50,
    ):
        df = pd.read_csv(csv_path)
        self.paths = df["path"].tolist()
        self.disk_paths = [csv_to_disk_path(p) for p in self.paths]
        self.labels = df["label"].to_numpy().astype(np.int64)
        self.uuids = [uuid_from_path(p) for p in self.paths]
        self.aug_tags = [aug_tag_from_path(p) for p in self.paths]

        self.fe = feature_extractor
        self.window_samples = int(window_s * feature_extractor.sampling_rate)
        self.window_s = window_s
        self.encoder_frames_per_sec = encoder_frames_per_sec
        # Encoder output frames after conv-stride-2:
        self.encoder_frames = int(window_s * encoder_frames_per_sec)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        audio, sr = sf.read(self.disk_paths[idx], dtype="float32")
        assert sr == self.fe.sampling_rate, f"unexpected sample rate {sr}"
        # Truncate or pad in WhisperFeatureExtractor; remember original length.
        duration_s = len(audio) / sr
        if len(audio) > self.window_samples:
            audio = audio[: self.window_samples]
            duration_s = self.window_s

        feats = self.fe(
            audio,
            sampling_rate=sr,
            return_tensors="pt",
            padding="max_length",
            max_length=self.window_samples,
            truncation=True,
            do_normalize=True,
        ).input_features.squeeze(0)  # (80, T)

        valid = max(1, min(self.encoder_frames, math.ceil(duration_s * self.encoder_frames_per_sec)))

        return {
            "input_features": feats,  # (80, T)
            "label": int(self.labels[idx]),
            "valid_frames": valid,
            "idx": idx,
        }


def collate_fn(batch):
    return {
        "input_features": torch.stack([b["input_features"] for b in batch]),
        "label": torch.tensor([b["label"] for b in batch], dtype=torch.float32),
        "valid_frames": torch.tensor([b["valid_frames"] for b in batch], dtype=torch.long),
        "idx": torch.tensor([b["idx"] for b in batch], dtype=torch.long),
    }


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


class FillerWhisperModel(nn.Module):
    """Whisper-Tiny encoder + smart-turn-style attention-pooled MLP head."""

    def __init__(self, window_s: float = 2.0):
        super().__init__()
        full = WhisperModel.from_pretrained("openai/whisper-tiny")
        self.encoder = full.encoder

        # Shrink positional embedding from 1500 -> N where N = window_s * 50.
        target = int(window_s * 50)
        old_pe = self.encoder.embed_positions.weight.data
        d_model = old_pe.shape[1]
        assert target <= old_pe.shape[0], f"window too long: {target} > {old_pe.shape[0]}"
        new_emb = nn.Embedding(target, d_model)
        new_emb.weight.data.copy_(old_pe[:target])
        self.encoder.embed_positions = new_emb
        self.encoder.config.max_source_positions = target
        self.encoder_frames = target
        self.d_model = d_model

        # Smart-turn head -- copied verbatim from smart-turn/train.py:73-87
        self.pool_attention = nn.Sequential(
            nn.Linear(d_model, 256),
            nn.Tanh(),
            nn.Linear(256, 1),
        )
        self.classifier = nn.Sequential(
            nn.Linear(d_model, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

        # Init head weights as in smart-turn (Normal mean=0 std=0.1).
        for mod in list(self.pool_attention) + list(self.classifier):
            if isinstance(mod, nn.Linear):
                mod.weight.data.normal_(mean=0.0, std=0.1)
                if mod.bias is not None:
                    mod.bias.data.zero_()

    def freeze_encoder(self, freeze: bool = True) -> None:
        for p in self.encoder.parameters():
            p.requires_grad = not freeze

    def unfreeze_last_blocks(self, n_blocks: int) -> None:
        # Freeze everything in the encoder first
        for p in self.encoder.parameters():
            p.requires_grad = False
        # Unfreeze the last n encoder layers, the final layer_norm, and
        # the (now-smaller) positional embedding.
        for layer in self.encoder.layers[-n_blocks:]:
            for p in layer.parameters():
                p.requires_grad = True
        for p in self.encoder.layer_norm.parameters():
            p.requires_grad = True
        for p in self.encoder.embed_positions.parameters():
            p.requires_grad = True

    def forward(
        self,
        input_features: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        valid_frames: Optional[torch.Tensor] = None,
    ) -> dict:
        # input_features: (B, 80, T_mel)  where T_mel = 2 * encoder_frames.
        h = self.encoder(input_features=input_features).last_hidden_state  # (B, T, d)
        B, T, _ = h.shape

        att = self.pool_attention(h)  # (B, T, 1)
        if valid_frames is not None:
            idx = torch.arange(T, device=h.device).unsqueeze(0)  # (1, T)
            valid = valid_frames.unsqueeze(1)  # (B, 1)
            keep = idx < valid  # (B, T)
            att = att.masked_fill(~keep.unsqueeze(-1), float("-inf"))
        att_w = F.softmax(att, dim=1)
        pooled = (h * att_w).sum(dim=1)  # (B, d)

        logits = self.classifier(pooled).squeeze(-1)  # (B,)

        out = {"logits": logits}
        if labels is not None:
            # Dynamic pos_weight per smart-turn:124-125.
            pos = (labels > 0.5).sum().clamp(min=1)
            neg = (labels < 0.5).sum().clamp(min=1)
            pos_weight = (neg.float() / pos.float()).clamp(0.1, 10.0)
            loss = F.binary_cross_entropy_with_logits(
                logits, labels.float(), pos_weight=pos_weight
            )
            out["loss"] = loss
        return out


# ---------------------------------------------------------------------------
# Train / eval
# ---------------------------------------------------------------------------


def evaluate(model, loader, device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (probs, labels, idxs)."""
    model.eval()
    all_probs, all_labels, all_idx = [], [], []
    with torch.inference_mode():
        for batch in loader:
            out = model(
                input_features=batch["input_features"].to(device),
                valid_frames=batch["valid_frames"].to(device),
            )
            all_probs.append(torch.sigmoid(out["logits"]).float().cpu().numpy())
            all_labels.append(batch["label"].numpy())
            all_idx.append(batch["idx"].numpy())
    return (
        np.concatenate(all_probs),
        np.concatenate(all_labels).astype(np.int64),
        np.concatenate(all_idx),
    )


def metric_block(probs, labels, threshold=0.5) -> dict:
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


def fmt_row(name, m):
    return (
        f"  {name:24s} n={m['n']:5d}  "
        f"acc={m['accuracy']:.4f}  f1={m['f1']:.4f}  auc={m['auc']:.4f}  "
        f"(tn={m['tn']} fp={m['fp']} fn={m['fn']} tp={m['tp']})"
    )


def train_one_epoch(model, loader, optim, scheduler, device, *, epoch: int, log_every: int = 50):
    model.train()
    t0 = time.perf_counter()
    running_loss, running_n = 0.0, 0
    for step, batch in enumerate(loader, start=1):
        out = model(
            input_features=batch["input_features"].to(device, non_blocking=True),
            labels=batch["label"].to(device, non_blocking=True),
            valid_frames=batch["valid_frames"].to(device, non_blocking=True),
        )
        loss = out["loss"]
        optim.zero_grad()
        loss.backward()
        optim.step()
        if scheduler is not None:
            scheduler.step()
        running_loss += float(loss.item()) * batch["label"].shape[0]
        running_n += batch["label"].shape[0]
        if step % log_every == 0:
            rate = running_n / (time.perf_counter() - t0)
            cur_lr = optim.param_groups[0]["lr"]
            print(
                f"    epoch {epoch} step {step:5d}  "
                f"loss={running_loss / running_n:.4f}  "
                f"lr={cur_lr:.2e}  rate={rate:5.1f} clips/s",
                flush=True,
            )
    print(
        f"    epoch {epoch} done  avg_loss={running_loss / running_n:.4f}  "
        f"elapsed={time.perf_counter() - t0:.1f}s",
        flush=True,
    )


def run_phase(
    model, train_loader, val_loader, device,
    *,
    phase_name: str,
    epochs: int,
    head_lr: float,
    encoder_lr: Optional[float],
    warmup_ratio: float = 0.1,
    weight_decay: float = 0.01,
):
    head_params = list(model.pool_attention.parameters()) + list(model.classifier.parameters())
    encoder_params = [p for p in model.encoder.parameters() if p.requires_grad]
    param_groups = [{"params": head_params, "lr": head_lr}]
    if encoder_params and encoder_lr is not None:
        param_groups.append({"params": encoder_params, "lr": encoder_lr})
    optim = torch.optim.AdamW(param_groups, weight_decay=weight_decay)

    total_steps = epochs * len(train_loader)
    warmup_steps = max(1, int(total_steps * warmup_ratio))

    def lr_lambda(step):
        if step < warmup_steps:
            return step / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optim, lr_lambda)

    print(f"\n>>> {phase_name}: {epochs} epochs, "
          f"head_lr={head_lr}, encoder_lr={encoder_lr}, "
          f"trainable params = {sum(p.numel() for g in param_groups for p in g['params']):,}")

    best_auc = -1.0
    best_state = None
    for epoch in range(1, epochs + 1):
        train_one_epoch(model, train_loader, optim, scheduler, device, epoch=epoch)
        probs, labels, _ = evaluate(model, val_loader, device)
        m = metric_block(probs, labels)
        print(fmt_row(f"{phase_name} val @epoch{epoch}", m))
        if m["auc"] > best_auc:
            best_auc = m["auc"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    print(f"<<< {phase_name} best val AUC = {best_auc:.4f}")
    return best_auc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window-s", type=float, default=2.0)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--phase1-epochs", type=int, default=3)
    ap.add_argument("--phase1-lr", type=float, default=1e-3)
    ap.add_argument("--phase2-epochs", type=int, default=3)
    ap.add_argument("--phase2-head-lr", type=float, default=1e-4)
    ap.add_argument("--phase2-encoder-lr", type=float, default=1e-5)
    ap.add_argument("--unfreeze-last-n", type=int, default=2)
    ap.add_argument("--limit-train", type=int, default=None)
    ap.add_argument("--limit-eval", type=int, default=None)
    ap.add_argument("--run-name", type=str, default=None)
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    run_name = args.run_name or time.strftime("run_%Y%m%d_%H%M%S")
    run_dir = os.path.join(OUT_DIR, run_name)
    os.makedirs(run_dir, exist_ok=True)
    print(f"run_dir = {run_dir}")

    device = pick_device()
    print(f"device = {device}")
    torch.manual_seed(0)

    fe = WhisperFeatureExtractor.from_pretrained(
        "openai/whisper-tiny", chunk_length=int(args.window_s)
    )
    print(f"feature extractor: chunk_length={fe.chunk_length}s, n_samples={fe.n_samples}, "
          f"nb_max_frames={fe.nb_max_frames}")

    train_ds = FillerDataset(os.path.join(DATASET_DIR, "train.csv"), fe, args.window_s)
    val_ds = FillerDataset(os.path.join(DATASET_DIR, "val.csv"), fe, args.window_s)
    test_ds = FillerDataset(os.path.join(DATASET_DIR, "test.csv"), fe, args.window_s)
    if args.limit_train:
        train_ds.paths = train_ds.paths[: args.limit_train]
        train_ds.disk_paths = train_ds.disk_paths[: args.limit_train]
        train_ds.labels = train_ds.labels[: args.limit_train]
        train_ds.uuids = train_ds.uuids[: args.limit_train]
        train_ds.aug_tags = train_ds.aug_tags[: args.limit_train]
    if args.limit_eval:
        for ds in (val_ds, test_ds):
            ds.paths = ds.paths[: args.limit_eval]
            ds.disk_paths = ds.disk_paths[: args.limit_eval]
            ds.labels = ds.labels[: args.limit_eval]
            ds.uuids = ds.uuids[: args.limit_eval]
            ds.aug_tags = ds.aug_tags[: args.limit_eval]

    print(f"train={len(train_ds)}  val={len(val_ds)}  test={len(test_ds)}")

    common_loader_kwargs = dict(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        persistent_workers=args.num_workers > 0,
    )
    train_loader = DataLoader(train_ds, shuffle=True, **common_loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **common_loader_kwargs)
    test_loader = DataLoader(test_ds, shuffle=False, **common_loader_kwargs)

    model = FillerWhisperModel(window_s=args.window_s).to(device)
    print(f"encoder_frames = {model.encoder_frames}, d_model = {model.d_model}")
    print(f"total params: {sum(p.numel() for p in model.parameters()):,}")

    # ---- Phase 1: head only ----
    model.freeze_encoder(True)
    run_phase(
        model, train_loader, val_loader, device,
        phase_name="phase1_head",
        epochs=args.phase1_epochs,
        head_lr=args.phase1_lr,
        encoder_lr=None,
    )

    # ---- Phase 2: unfreeze last N encoder blocks ----
    model.unfreeze_last_blocks(args.unfreeze_last_n)
    run_phase(
        model, train_loader, val_loader, device,
        phase_name="phase2_unfrozen",
        epochs=args.phase2_epochs,
        head_lr=args.phase2_head_lr,
        encoder_lr=args.phase2_encoder_lr,
    )

    # ---- Final eval ----
    print("\n=== Final evaluation ===")
    val_probs, val_labels, _ = evaluate(model, val_loader, device)
    test_probs, test_labels, test_idx = evaluate(model, test_loader, device)

    train_uuids = set(train_ds.uuids)
    test_uuids = [test_ds.uuids[i] for i in test_idx]
    test_aug_tags = [test_ds.aug_tags[i] for i in test_idx]
    disjoint_mask = np.array([u not in train_uuids for u in test_uuids], dtype=bool)

    summary = {
        "val": metric_block(val_probs, val_labels),
        "test_full": metric_block(test_probs, test_labels),
        "test_uuid_disjoint": metric_block(test_probs[disjoint_mask], test_labels[disjoint_mask]),
        "per_aug_tag": {},
        "config": vars(args),
        "baseline_reference": {
            "val_auc": 0.9014,
            "test_auc": 0.8976,
            "uuid_disjoint_auc": 0.9097,
            "model": "mlp",
            "pool": "mean_masked",
        },
    }
    print(fmt_row("val", summary["val"]))
    print(fmt_row("test_full", summary["test_full"]))
    print(fmt_row("test_uuid_disjoint", summary["test_uuid_disjoint"]))

    print("\nStratified test metrics by augmentation tag:")
    tags_arr = np.array(test_aug_tags)
    for tag in sorted(set(test_aug_tags)):
        sel = tags_arr == tag
        m = metric_block(test_probs[sel], test_labels[sel])
        summary["per_aug_tag"][tag] = m
        print(fmt_row(f"test/{tag}", m))

    # ---- Save ----
    ckpt_path = os.path.join(run_dir, "model.pt")
    torch.save({"state_dict": model.state_dict(), "config": vars(args)}, ckpt_path)
    print(f"\nsaved checkpoint -> {ckpt_path}")

    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"wrote summary -> {os.path.join(run_dir, 'summary.json')}")


if __name__ == "__main__":
    main()
