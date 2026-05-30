"""Smart-turn-style head on a frozen DistilHuBERT encoder.

Mirrors whisper-train-exp/train.py (v2 head-only recipe) but with two
architectural fixes that come for free with DistilHuBERT:

  * Whisper required slicing the positional embedding from 1500 to 100
    rows to fit a 2s window. That slicing turned out to be costly
    (see v1/v2 results in the whisper README). DistilHuBERT handles
    variable-length input natively; no slicing.

  * Whisper's HF encoder hard-codes attention_mask=None in every layer,
    so padded silence positions contaminated signal positions via
    self-attention (the thing v4 tried and failed to fix).
    DistilHuBERT's HF model accepts attention_mask natively and routes
    it through every self-attention layer. No monkey-patching.

Architecture (encoder frozen, head only):
  raw audio (16 kHz, padded to 2s)
    -> Wav2Vec2FeatureExtractor (with attention_mask)
    -> DistilHuBERT encoder (frozen)              -> (B, ~99, 768)
    -> learned attention pool, masked over valid_frames
    -> 3-layer MLP head (768 -> 256 -> 64 -> 1)
    -> BCEWithLogits + dynamic pos_weight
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
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoFeatureExtractor, AutoModel

DATASET_DIR = "/Users/ranjit/Home/filler-research/asr-filler-exp/dataset"
OUT_DIR = "/Users/ranjit/Home/filler-research/asr-filler-exp/distilhubert-train-exp/runs"
UUID_RE = re.compile(r"^([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})_")
AUG_RE = re.compile(r"_(orig|aug\d_\w+)\.wav$")

MODEL_ID = "ntu-spml/distilhubert"
SAMPLING_RATE = 16000
WINDOW_S = 2.0
WINDOW_SAMPLES = int(WINDOW_S * SAMPLING_RATE)
ENCODER_FRAMES_PER_SEC = 49.5
ENCODER_FRAMES_PER_WINDOW = 99
HIDDEN_SIZE = 768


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


class FillerAudioDataset(Dataset):
    """Returns raw waveform (already padded to WINDOW_SAMPLES) + meta.

    Audio is read with soundfile (~0.2 ms/file). Padding happens here so
    the dataloader workers do the I/O and the GPU sees a single fixed
    (B, 32000) tensor + sample-level (B, 32000) attention_mask.
    """

    def __init__(self, csv_path: str):
        df = pd.read_csv(csv_path)
        self.paths = df["path"].tolist()
        self.disk_paths = [csv_to_disk_path(p) for p in self.paths]
        self.labels = df["label"].to_numpy().astype(np.int64)
        self.uuids = [uuid_from_path(p) for p in self.paths]
        self.aug_tags = [aug_tag_from_path(p) for p in self.paths]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        audio, sr = sf.read(self.disk_paths[idx], dtype="float32")
        assert sr == SAMPLING_RATE
        duration_s = float(len(audio) / sr)
        if len(audio) > WINDOW_SAMPLES:
            audio = audio[:WINDOW_SAMPLES]
            duration_s = WINDOW_S
        # Pad to fixed length on right
        if len(audio) < WINDOW_SAMPLES:
            audio = np.concatenate(
                [audio, np.zeros(WINDOW_SAMPLES - len(audio), dtype=np.float32)]
            )
        # Sample-level attention mask (1 for real audio, 0 for pad)
        n_real = int(round(duration_s * SAMPLING_RATE))
        attn = np.zeros(WINDOW_SAMPLES, dtype=np.int64)
        attn[:n_real] = 1
        # Frame-level valid frames for the head's attention pool
        valid_frames = max(1, min(
            ENCODER_FRAMES_PER_WINDOW,
            math.ceil(duration_s * ENCODER_FRAMES_PER_SEC),
        ))
        return {
            "input_values": torch.from_numpy(audio),         # (32000,)
            "attention_mask": torch.from_numpy(attn),        # (32000,)
            "valid_frames": valid_frames,
            "label": int(self.labels[idx]),
            "idx": idx,
        }


def collate(batch):
    return {
        "input_values": torch.stack([b["input_values"] for b in batch]),
        "attention_mask": torch.stack([b["attention_mask"] for b in batch]),
        "valid_frames": torch.tensor([b["valid_frames"] for b in batch], dtype=torch.long),
        "label": torch.tensor([b["label"] for b in batch], dtype=torch.float32),
        "idx": torch.tensor([b["idx"] for b in batch], dtype=torch.long),
    }


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


class FillerDistilHubertModel(nn.Module):
    """Frozen DistilHuBERT + smart-turn-style attention-pooled MLP head."""

    def __init__(self):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(MODEL_ID)
        for p in self.encoder.parameters():
            p.requires_grad = False
        self.encoder.eval()

        d = self.encoder.config.hidden_size  # 768
        self.d_model = d

        self.pool_attention = nn.Sequential(
            nn.Linear(d, 256),
            nn.Tanh(),
            nn.Linear(256, 1),
        )
        self.classifier = nn.Sequential(
            nn.Linear(d, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.1),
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
        input_values: torch.Tensor,
        attention_mask: torch.Tensor,
        valid_frames: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> dict:
        # Frozen encoder forward -- skip autograd entirely for speed + memory.
        with torch.no_grad():
            out = self.encoder(input_values=input_values, attention_mask=attention_mask)
            h = out.last_hidden_state  # (B, T, 768)

        T = h.size(1)
        # Masked attention pool over valid frames
        att = self.pool_attention(h)  # (B, T, 1)
        idx = torch.arange(T, device=h.device).unsqueeze(0)  # (1, T)
        keep = idx < valid_frames.unsqueeze(1)  # (B, T)
        att = att.masked_fill(~keep.unsqueeze(-1), float("-inf"))
        att_w = F.softmax(att, dim=1)
        pooled = (h * att_w).sum(dim=1)  # (B, 768)

        logits = self.classifier(pooled).squeeze(-1)

        out_dict = {"logits": logits}
        if labels is not None:
            pos = (labels > 0.5).sum().clamp(min=1)
            neg = (labels < 0.5).sum().clamp(min=1)
            pos_weight = (neg.float() / pos.float()).clamp(0.1, 10.0)
            out_dict["loss"] = F.binary_cross_entropy_with_logits(
                logits, labels.float(), pos_weight=pos_weight
            )
        return out_dict


# ---------------------------------------------------------------------------
# Train / eval
# ---------------------------------------------------------------------------


def evaluate(model, loader, device):
    model.eval()
    probs, labels, idxs = [], [], []
    with torch.inference_mode():
        for batch in loader:
            out = model(
                input_values=batch["input_values"].to(device),
                attention_mask=batch["attention_mask"].to(device),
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


def train_one_epoch(model, loader, optim, scheduler, device, epoch, log_every=50):
    model.train()
    # Keep encoder in eval (frozen) regardless of train() above
    model.encoder.eval()
    t0 = time.perf_counter()
    running_loss, running_n = 0.0, 0
    for step, batch in enumerate(loader, start=1):
        out = model(
            input_values=batch["input_values"].to(device, non_blocking=True),
            attention_mask=batch["attention_mask"].to(device, non_blocking=True),
            valid_frames=batch["valid_frames"].to(device, non_blocking=True),
            labels=batch["label"].to(device, non_blocking=True),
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
            print(
                f"    epoch {epoch} step {step:4d}  "
                f"loss={running_loss/running_n:.4f}  "
                f"lr={optim.param_groups[0]['lr']:.2e}  "
                f"rate={rate:5.1f} clips/s",
                flush=True,
            )
    print(
        f"    epoch {epoch} done  avg_loss={running_loss/running_n:.4f}  "
        f"elapsed={time.perf_counter() - t0:.1f}s",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup-ratio", type=float, default=0.1)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--limit-train", type=int, default=None)
    ap.add_argument("--limit-eval", type=int, default=None)
    ap.add_argument("--run-name", default=None)
    args = ap.parse_args()

    run_name = args.run_name or time.strftime("distilhubert_%Y%m%d_%H%M%S")
    run_dir = os.path.join(OUT_DIR, run_name)
    os.makedirs(run_dir, exist_ok=True)
    print(f"run_dir = {run_dir}")

    device = pick_device()
    print(f"device = {device}")
    torch.manual_seed(0)

    train_ds = FillerAudioDataset(os.path.join(DATASET_DIR, "train.csv"))
    val_ds = FillerAudioDataset(os.path.join(DATASET_DIR, "val.csv"))
    test_ds = FillerAudioDataset(os.path.join(DATASET_DIR, "test.csv"))

    if args.limit_train:
        for attr in ("paths", "disk_paths", "uuids", "aug_tags"):
            setattr(train_ds, attr, getattr(train_ds, attr)[: args.limit_train])
        train_ds.labels = train_ds.labels[: args.limit_train]
    if args.limit_eval:
        for ds in (val_ds, test_ds):
            for attr in ("paths", "disk_paths", "uuids", "aug_tags"):
                setattr(ds, attr, getattr(ds, attr)[: args.limit_eval])
            ds.labels = ds.labels[: args.limit_eval]

    print(f"train={len(train_ds)}  val={len(val_ds)}  test={len(test_ds)}")

    common = dict(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        collate_fn=collate,
        persistent_workers=args.num_workers > 0,
    )
    train_loader = DataLoader(train_ds, shuffle=True, **common)
    val_loader = DataLoader(val_ds, shuffle=False, **common)
    test_loader = DataLoader(test_ds, shuffle=False, **common)

    model = FillerDistilHubertModel().to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"trainable head params = {trainable:,} / {total:,} ({trainable/total*100:.2f}%)")

    optim = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr, weight_decay=args.weight_decay,
    )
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
    history = []
    for epoch in range(1, args.epochs + 1):
        train_one_epoch(model, train_loader, optim, scheduler, device, epoch=epoch)
        probs, labels, _ = evaluate(model, val_loader, device)
        m = metric_block(probs, labels)
        print(fmt(f"val @epoch{epoch}", m))
        history.append({"epoch": epoch, "val": m})
        if m["auc"] > best_auc:
            best_auc = m["auc"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    print(f"\nbest val AUC = {best_auc:.4f}")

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
        "test_uuid_disjoint": metric_block(
            test_probs[disjoint_mask], test_labels[disjoint_mask]
        ),
        "per_aug_tag": {},
        "history": history,
        "config": vars(args),
        "baseline_b4_reference": {"val": 0.8809, "test": 0.8740, "disjoint": 0.8827},
        "whisper_b4_reference":  {"val": 0.9014, "test": 0.8976, "disjoint": 0.9097},
    }
    print(fmt("val", summary["val"]))
    print(fmt("test_full", summary["test_full"]))
    print(fmt("test_uuid_disjoint", summary["test_uuid_disjoint"]))

    print("\nStratified test metrics by augmentation tag:")
    tags = np.array(test_aug_tags)
    for tag in sorted(set(test_aug_tags)):
        sel = tags == tag
        m = metric_block(test_probs[sel], test_labels[sel])
        summary["per_aug_tag"][tag] = m
        print(fmt(f"test/{tag}", m))

    torch.save(
        {"state_dict": model.state_dict(), "config": vars(args)},
        os.path.join(run_dir, "model.pt"),
    )
    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nsaved -> {run_dir}")


if __name__ == "__main__":
    main()
