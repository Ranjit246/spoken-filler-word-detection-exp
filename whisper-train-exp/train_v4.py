"""V4: sliced-PE smart-turn model with two principled fixes.

Same architecture as v2 (max_source_positions = 100, 2s window, Whisper-Tiny
encoder fully frozen, smart-turn attention-pool + 3-layer MLP head).

What's different vs. v2:

  (A) Key-padding mask in encoder self-attention.
      HF's WhisperEncoder hard-codes attention_mask=None for every layer
      (see modeling_whisper.py:49). With max_source_positions=1500 this is
      harmless because attention naturally decays with relative distance;
      with max_source_positions=100, padded silence at positions 15-99
      contaminates signal positions 0-15 via self-attention. We replicate
      the encoder forward and propagate a real key-padding mask through
      each layer.

  (C) Energy-aware valid_mask, computed from the raw waveform's per-frame
      amplitude. Replaces the v2 "valid_frames = ceil(duration_s * 50)"
      with a per-clip relative threshold so leading/trailing silence
      inside the recorded clip is also excluded.

Both fixes are orthogonal. Phase 1 only (encoder frozen) -- the goal is to
test whether a sliced-window architecture *with these fixes* can match B4.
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

ENCODER_FRAMES_PER_SEC = 50          # Whisper encoder output rate
HOP_SAMPLES = 16000 // ENCODER_FRAMES_PER_SEC  # 320 samples = one encoder frame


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
# (C) energy-aware valid mask
# ---------------------------------------------------------------------------


def compute_valid_mask_audio(audio_padded: np.ndarray, encoder_frames: int) -> np.ndarray:
    """Per-encoder-frame boolean mask of "real audio" positions.

    Works directly on the 16kHz waveform so it is unaffected by Whisper /
    HF feature-extractor normalisation. Each encoder frame covers 320 audio
    samples (20 ms); a frame is "active" if its mean absolute amplitude
    exceeds 5% of the clip's peak amplitude. This is a simple per-clip
    relative threshold -- robust to quiet vs loud recordings.
    """
    n_samples = encoder_frames * HOP_SAMPLES
    audio = audio_padded[:n_samples]
    if audio.shape[0] < n_samples:
        audio = np.pad(audio, (0, n_samples - audio.shape[0]))
    frames = audio.reshape(encoder_frames, HOP_SAMPLES)
    energy = np.abs(frames).mean(axis=1)               # (encoder_frames,)
    peak = energy.max()
    if peak <= 0:
        mask = np.zeros(encoder_frames, dtype=bool)
        mask[0] = True
        return mask
    mask = energy > (peak * 0.05)
    if not mask.any():
        mask[0] = True
    return mask


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


class FillerDatasetV4(Dataset):
    def __init__(
        self,
        csv_path: str,
        feature_extractor: WhisperFeatureExtractor,
        window_s: float,
    ):
        df = pd.read_csv(csv_path)
        self.paths = df["path"].tolist()
        self.disk_paths = [csv_to_disk_path(p) for p in self.paths]
        self.labels = df["label"].to_numpy().astype(np.int64)
        self.uuids = [uuid_from_path(p) for p in self.paths]
        self.aug_tags = [aug_tag_from_path(p) for p in self.paths]

        self.fe = feature_extractor
        self.window_samples = int(window_s * feature_extractor.sampling_rate)
        self.encoder_frames = int(window_s * ENCODER_FRAMES_PER_SEC)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        audio, sr = sf.read(self.disk_paths[idx], dtype="float32")
        assert sr == self.fe.sampling_rate

        # Pad/trim to window in raw waveform space, so we can compute the
        # energy-aware mask before any feature-extractor normalisation.
        if audio.shape[0] > self.window_samples:
            audio_padded = audio[: self.window_samples]
        else:
            audio_padded = np.concatenate(
                [audio, np.zeros(self.window_samples - audio.shape[0], dtype=audio.dtype)]
            )

        feats = self.fe(
            audio_padded,
            sampling_rate=sr,
            return_tensors="pt",
            padding="max_length",
            max_length=self.window_samples,
            truncation=True,
            do_normalize=True,
        ).input_features.squeeze(0)   # (80, T_mel)

        valid_mask = compute_valid_mask_audio(audio_padded, self.encoder_frames)  # (encoder_frames,)

        return {
            "input_features": feats,
            "label": int(self.labels[idx]),
            "valid_mask": torch.from_numpy(valid_mask),  # bool
            "idx": idx,
        }


def collate(batch):
    return {
        "input_features": torch.stack([b["input_features"] for b in batch]),
        "label": torch.tensor([b["label"] for b in batch], dtype=torch.float32),
        "valid_mask": torch.stack([b["valid_mask"] for b in batch]),  # (B, T) bool
        "idx": torch.tensor([b["idx"] for b in batch], dtype=torch.long),
    }


# ---------------------------------------------------------------------------
# (A) masked encoder forward
# ---------------------------------------------------------------------------


def masked_encoder_forward(
    encoder: nn.Module,
    input_features: torch.Tensor,
    key_padding_mask: torch.Tensor,
) -> torch.Tensor:
    """Replicate WhisperEncoder.forward but propagate a real attention mask.

    Args:
        encoder:           a HF WhisperEncoder.
        input_features:    (B, 80, T_mel)
        key_padding_mask:  (B, encoder_frames) bool, True = valid (attend),
                           False = padded (mask).
    Returns:
        last_hidden_state: (B, encoder_frames, d_model)
    """
    inputs_embeds = F.gelu(encoder.conv1(input_features))
    inputs_embeds = F.gelu(encoder.conv2(inputs_embeds))
    inputs_embeds = inputs_embeds.permute(0, 2, 1)   # (B, T, d)

    all_positions = torch.arange(
        encoder.embed_positions.num_embeddings, device=inputs_embeds.device
    )
    hidden_states = inputs_embeds + encoder.embed_positions(all_positions)
    hidden_states = F.dropout(hidden_states, p=encoder.dropout, training=encoder.training)

    # HF eager attention expects an additive mask broadcastable to
    # (B, num_heads, query_len, key_len). 0 = attend, large negative = mask.
    B, T, _ = hidden_states.shape
    inv = (~key_padding_mask).view(B, 1, 1, T)
    attn_mask = torch.zeros(B, 1, 1, T, dtype=hidden_states.dtype, device=hidden_states.device)
    attn_mask = attn_mask.masked_fill(inv, torch.finfo(hidden_states.dtype).min)

    for layer in encoder.layers:
        if encoder.training and torch.rand([]).item() < encoder.layerdrop:
            continue
        hidden_states = layer(hidden_states, attn_mask)

    return encoder.layer_norm(hidden_states)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


class FillerWhisperModelV4(nn.Module):
    def __init__(self, window_s: float = 2.0):
        super().__init__()
        # Force eager attention so attention_mask is honoured cleanly.
        full = WhisperModel.from_pretrained(
            "openai/whisper-tiny", attn_implementation="eager"
        )
        self.encoder = full.encoder

        target = int(window_s * ENCODER_FRAMES_PER_SEC)
        old_pe = self.encoder.embed_positions.weight.data
        d_model = old_pe.shape[1]
        assert target <= old_pe.shape[0]
        new_emb = nn.Embedding(target, d_model)
        new_emb.weight.data.copy_(old_pe[:target])
        self.encoder.embed_positions = new_emb
        self.encoder.config.max_source_positions = target
        self.encoder_frames = target
        self.d_model = d_model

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
        for mod in list(self.pool_attention) + list(self.classifier):
            if isinstance(mod, nn.Linear):
                mod.weight.data.normal_(mean=0.0, std=0.1)
                if mod.bias is not None:
                    mod.bias.data.zero_()

    def freeze_encoder(self, freeze: bool = True) -> None:
        for p in self.encoder.parameters():
            p.requires_grad = not freeze

    def forward(
        self,
        input_features: torch.Tensor,
        valid_mask: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> dict:
        h = masked_encoder_forward(self.encoder, input_features, valid_mask)  # (B, T, d)
        B, T, _ = h.shape

        att = self.pool_attention(h)                                        # (B, T, 1)
        att = att.masked_fill(~valid_mask.unsqueeze(-1), float("-inf"))
        att_w = F.softmax(att, dim=1)
        pooled = (h * att_w).sum(dim=1)                                     # (B, d)

        logits = self.classifier(pooled).squeeze(-1)                        # (B,)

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


def evaluate(model, loader, device):
    model.eval()
    probs, labels, idxs = [], [], []
    with torch.inference_mode():
        for batch in loader:
            out = model(
                input_features=batch["input_features"].to(device),
                valid_mask=batch["valid_mask"].to(device),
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
    t0 = time.perf_counter()
    running_loss, running_n = 0.0, 0
    for step, batch in enumerate(loader, start=1):
        out = model(
            input_features=batch["input_features"].to(device, non_blocking=True),
            labels=batch["label"].to(device, non_blocking=True),
            valid_mask=batch["valid_mask"].to(device, non_blocking=True),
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
                f"loss={running_loss / running_n:.4f}  "
                f"lr={optim.param_groups[0]['lr']:.2e}  "
                f"rate={rate:5.1f} clips/s",
                flush=True,
            )
    print(
        f"    epoch {epoch} done  avg_loss={running_loss / running_n:.4f}  "
        f"elapsed={time.perf_counter() - t0:.1f}s",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window-s", type=float, default=2.0)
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

    run_name = args.run_name or time.strftime("v4_%Y%m%d_%H%M%S")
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

    train_ds = FillerDatasetV4(os.path.join(DATASET_DIR, "train.csv"), fe, args.window_s)
    val_ds = FillerDatasetV4(os.path.join(DATASET_DIR, "val.csv"), fe, args.window_s)
    test_ds = FillerDatasetV4(os.path.join(DATASET_DIR, "test.csv"), fe, args.window_s)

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

    model = FillerWhisperModelV4(window_s=args.window_s).to(device)
    model.freeze_encoder(True)
    print(f"encoder_frames = {model.encoder_frames}  d_model = {model.d_model}")
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"trainable params = {trainable:,} / {total:,}")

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
        print(fmt(f"v4 val @epoch{epoch}", m))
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
        "test_uuid_disjoint": metric_block(test_probs[disjoint_mask], test_labels[disjoint_mask]),
        "per_aug_tag": {},
        "history": history,
        "config": vars(args),
        "fixes_applied": {
            "A_encoder_attention_mask": True,
            "C_energy_aware_valid_mask": True,
        },
        "baseline_reference": {"val": 0.9014, "test": 0.8976, "disjoint": 0.9097},
        "v2_reference":       {"val": 0.8888, "test": 0.8811, "disjoint": 0.8920},
        "v3_reference":       {"val": 0.8953, "test": 0.8946, "disjoint": 0.9036},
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
