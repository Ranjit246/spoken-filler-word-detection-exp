"""Precompute frozen Whisper-Tiny encoder features for the baseline.

For each WAV in {train,val,test}.csv we store two pooled embeddings:
  - mean_full:   mean over all 1500 encoder frames (the naive baseline,
                 includes ~99% silence/padding for sub-second clips)
  - mean_masked: mean over only the frames covering the actual audio
                 (valid_frames = max(1, ceil(duration_s * 50)))

Comparing the two tells us how much the padding dilution hurts.

Output: one .npz per split under train-exp/features/<split>.npz
with arrays: mean_full (N, 384), mean_masked (N, 384), labels (N,),
duration_s (N,), valid_frames (N,), paths (N,), uuids (N,)
"""

from __future__ import annotations

import argparse
import math
import os
import re
import time
from typing import Iterable

import numpy as np
import pandas as pd
import torch
import whisper

DATASET_DIR = "/Users/ranjit/Home/filler-research/whisper-tiny-exp/train-exp/dataset"
OUT_DIR = "/Users/ranjit/Home/filler-research/whisper-tiny-exp/train-exp/baseline/features"
UUID_RE = re.compile(r"^([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})_")

ENCODER_FRAMES_PER_SEC = 50  # Whisper: 20ms hop -> 50Hz frame rate at the encoder output


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def uuid_from_path(path: str) -> str:
    m = UUID_RE.match(os.path.basename(path))
    if not m:
        raise ValueError(f"could not extract UUID from {path!r}")
    return m.group(1)


def csv_to_disk_path(csv_path: str) -> str:
    """CSV uses 'filler_mel/<f>.wav'; on disk the dir is 'filler/<f>.wav'."""
    folder, fname = csv_path.split("/", 1)
    folder = folder.replace("_mel", "")
    return os.path.join(DATASET_DIR, folder, fname)


def chunked(seq, size):
    for i in range(0, len(seq), size):
        yield seq[i : i + size]


@torch.inference_mode()
def encode_split(model, device: str, df: pd.DataFrame, batch_size: int) -> dict:
    n = len(df)
    mean_full = np.empty((n, 384), dtype=np.float32)
    mean_masked = np.empty((n, 384), dtype=np.float32)
    durations = np.empty(n, dtype=np.float32)
    valid_frames = np.empty(n, dtype=np.int32)

    paths = df["path"].tolist()
    disk_paths = [csv_to_disk_path(p) for p in paths]

    t0 = time.perf_counter()
    last_log = t0

    for batch_start in range(0, n, batch_size):
        batch_end = min(batch_start + batch_size, n)
        idxs = list(range(batch_start, batch_end))

        mels = []
        batch_durations = []
        batch_valid = []
        for i in idxs:
            audio = whisper.load_audio(disk_paths[i])  # 16kHz mono float32
            duration_s = float(len(audio) / 16000.0)
            audio = whisper.pad_or_trim(audio)
            mel = whisper.log_mel_spectrogram(audio)  # (80, 3000) on CPU
            mels.append(mel)
            batch_durations.append(duration_s)
            vf = max(1, min(1500, math.ceil(duration_s * ENCODER_FRAMES_PER_SEC)))
            batch_valid.append(vf)

        mel_batch = torch.stack(mels, dim=0).to(device)  # (B, 80, 3000)
        feats = model.encoder(mel_batch)  # (B, 1500, 384)
        # Full mean
        mf = feats.mean(dim=1)  # (B, 384)
        # Masked mean: average only the first valid_frames of each row
        max_vf = max(batch_valid)
        # We can do this efficiently with a 0/1 mask of shape (B, max_vf, 1).
        mask = torch.zeros((feats.size(0), max_vf), dtype=feats.dtype, device=device)
        for j, vf in enumerate(batch_valid):
            mask[j, :vf] = 1.0
        denom = torch.tensor(batch_valid, dtype=feats.dtype, device=device).unsqueeze(1)  # (B, 1)
        mm = (feats[:, :max_vf, :] * mask.unsqueeze(-1)).sum(dim=1) / denom  # (B, 384)

        mean_full[batch_start:batch_end] = mf.detach().cpu().numpy()
        mean_masked[batch_start:batch_end] = mm.detach().cpu().numpy()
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
        "mean_full": mean_full,
        "mean_masked": mean_masked,
        "labels": df["label"].to_numpy().astype(np.int8),
        "duration_s": durations,
        "valid_frames": valid_frames,
        "paths": np.array(paths),
        "uuids": np.array([uuid_from_path(p) for p in paths]),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["val", "test", "train"])
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None, help="cap rows per split (for smoke tests)")
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)

    device = pick_device()
    print(f"device = {device}")
    model = whisper.load_model("tiny", device=device)
    model.eval()
    print("loaded whisper-tiny encoder")

    for split in args.splits:
        csv_path = os.path.join(DATASET_DIR, f"{split}.csv")
        df = pd.read_csv(csv_path)
        if args.limit:
            df = df.head(args.limit)
        print(f"\n=== {split}  ({len(df)} rows) ===")
        t0 = time.perf_counter()
        data = encode_split(model, device, df, args.batch_size)
        dt = time.perf_counter() - t0
        out_path = os.path.join(OUT_DIR, f"{split}.npz")
        np.savez_compressed(out_path, **data)
        size_mb = os.path.getsize(out_path) / 1e6
        print(f"saved {out_path}  ({size_mb:.1f} MB)  elapsed={dt/60:.2f}min")


if __name__ == "__main__":
    main()
