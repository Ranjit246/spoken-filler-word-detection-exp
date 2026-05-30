"""Precompute Whisper-Tiny features at a 2s encoder context (sliced PE @ 100).

Mirrors precompute_full_window.py but matches v2/v4's encoder setup:
  * Audio padded/trimmed to 2 s (32000 samples)
  * Log-mel -> (80, 200)
  * Encoder's positional_embedding sliced from 1500 to the first 100 rows
  * Encoder forward yields (B, 100, 384)
  * Cache all 100 frames per clip

Output: ../features_2s_window/{split}.npz with
    features      (N, 100, 384) float16
    labels        (N,) int8
    valid_frames  (N,) int32        -- ceil(duration_s * 50), capped at 100
    duration_s    (N,) float32
    paths, uuids, aug_tags
"""

from __future__ import annotations

import argparse
import math
import os
import re
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import whisper

DATASET_DIR = "/Users/ranjit/Home/filler-research/asr-filler-exp/dataset"
OUT_DIR = "/Users/ranjit/Home/filler-research/asr-filler-exp/whisper-train-exp/features_2s_window"
UUID_RE = re.compile(r"^([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})_")
AUG_RE = re.compile(r"_(orig|aug\d_\w+)\.wav$")

ENCODER_FRAMES_PER_SEC = 50
WINDOW_S = 2.0
WINDOW_FRAMES = int(WINDOW_S * ENCODER_FRAMES_PER_SEC)  # 100 encoder frames
WINDOW_MEL_FRAMES = WINDOW_FRAMES * 2                    # 200 mel frames (conv stride 2)
WINDOW_SAMPLES = int(WINDOW_S * 16000)                   # 32000


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def uuid_from_path(p: str) -> str:
    m = UUID_RE.match(os.path.basename(p))
    if not m:
        raise ValueError(f"could not extract UUID from {p!r}")
    return m.group(1)


def aug_tag_from_path(p: str) -> str:
    m = AUG_RE.search(os.path.basename(p))
    return m.group(1) if m else "unknown"


def csv_to_disk_path(csv_path: str) -> str:
    folder, fname = csv_path.split("/", 1)
    return os.path.join(DATASET_DIR, folder.replace("_mel", ""), fname)


def build_sliced_encoder(device: str):
    """Load whisper-tiny encoder and slice the positional embedding to size 100."""
    model = whisper.load_model("tiny", device=device)
    enc = model.encoder
    # Slice positional_embedding [1500, 384] -> [100, 384]
    with torch.no_grad():
        new_pe = enc.positional_embedding[:WINDOW_FRAMES].clone()
    enc.positional_embedding = nn.Parameter(new_pe, requires_grad=False)
    enc.eval()
    return enc


@torch.inference_mode()
def encode_split(encoder, device, df, batch_size) -> dict:
    n = len(df)
    feats_out = np.empty((n, WINDOW_FRAMES, 384), dtype=np.float16)
    durations = np.empty(n, dtype=np.float32)
    valid_frames = np.empty(n, dtype=np.int32)

    paths = df["path"].tolist()
    disk_paths = [csv_to_disk_path(p) for p in paths]

    t0 = time.perf_counter()
    last_log = t0

    for batch_start in range(0, n, batch_size):
        batch_end = min(batch_start + batch_size, n)
        idxs = list(range(batch_start, batch_end))

        mels, batch_durations, batch_valid = [], [], []
        for i in idxs:
            audio = whisper.load_audio(disk_paths[i])
            duration_s = float(len(audio) / 16000.0)
            # Pad/trim to 2 s (32000 samples), NOT 30 s.
            audio = whisper.pad_or_trim(audio, length=WINDOW_SAMPLES)
            mel = whisper.log_mel_spectrogram(audio)  # (80, 200) for 2 s
            assert mel.shape[-1] == WINDOW_MEL_FRAMES, mel.shape
            mels.append(mel)
            batch_durations.append(duration_s)
            vf = max(1, min(WINDOW_FRAMES, math.ceil(duration_s * ENCODER_FRAMES_PER_SEC)))
            batch_valid.append(vf)

        mel_batch = torch.stack(mels, dim=0).to(device)   # (B, 80, 200)
        out = encoder(mel_batch)                          # (B, 100, 384)
        feats = out.to(torch.float16).cpu().numpy()

        feats_out[batch_start:batch_end] = feats
        durations[batch_start:batch_end] = np.asarray(batch_durations, dtype=np.float32)
        valid_frames[batch_start:batch_end] = np.asarray(batch_valid, dtype=np.int32)

        now = time.perf_counter()
        if now - last_log > 10.0 or batch_end == n:
            rate = batch_end / (now - t0)
            eta = (n - batch_end) / rate if rate > 0 else 0
            print(
                f"  {batch_end:6d}/{n}  ({batch_end/n*100:5.1f}%)  "
                f"rate={rate:6.1f} clips/s  eta={eta/60:.1f}min",
                flush=True,
            )
            last_log = now

    return {
        "features": feats_out,
        "labels": df["label"].to_numpy().astype(np.int8),
        "valid_frames": valid_frames,
        "duration_s": durations,
        "paths": np.array(paths),
        "uuids": np.array([uuid_from_path(p) for p in paths]),
        "aug_tags": np.array([aug_tag_from_path(p) for p in paths]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["val", "test", "train"])
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    device = pick_device()
    print(f"device = {device}")
    print(f"window = {WINDOW_S}s -- {WINDOW_MEL_FRAMES} mel frames, {WINDOW_FRAMES} encoder frames")
    encoder = build_sliced_encoder(device)
    print(f"positional_embedding shape after slice: {tuple(encoder.positional_embedding.shape)}")

    for split in args.splits:
        csv_path = os.path.join(DATASET_DIR, f"{split}.csv")
        df = pd.read_csv(csv_path)
        if args.limit:
            df = df.head(args.limit)
        print(f"\n=== {split}  ({len(df)} rows) ===")
        t0 = time.perf_counter()
        data = encode_split(encoder, device, df, args.batch_size)
        dt = time.perf_counter() - t0
        out_path = os.path.join(OUT_DIR, f"{split}.npz")
        np.savez_compressed(out_path, **data)
        size_mb = os.path.getsize(out_path) / 1e6
        print(f"saved {out_path}  ({size_mb:.1f} MB)  elapsed={dt/60:.2f}min")


if __name__ == "__main__":
    main()
