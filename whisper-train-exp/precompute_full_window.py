"""Precompute frozen Whisper-Tiny encoder features at the full 30s context.

Unlike precompute_features.py (which only saved pooled vectors), this script
saves the first ``keep_frames`` frames of the encoder's (1500, 384) output
per clip -- enough to attention-pool a smart-turn-style head on top.

The encoder is run at its native 30s context (max_source_positions = 1500,
no positional-embedding slicing), so each frame's representation reflects
the encoder's full pretrained behaviour. The first ~60 frames @ 50Hz cover
1.2 s of audio -- comfortably above this dataset's max clip duration of
1.11 s.

Output: features_full/{split}.npz with arrays
    features      (N, keep_frames, 384) float16   -- first ``keep_frames`` encoder outputs
    labels        (N,) int8
    valid_frames  (N,) int32                       -- ceil(duration_s * 50), capped at keep_frames
    duration_s    (N,) float32
    paths         (N,) <U...
    uuids         (N,) <U...
    aug_tags      (N,) <U...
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
import whisper

DATASET_DIR = "/Users/ranjit/Home/filler-research/whisper-tiny-exp/train-exp/dataset"
OUT_DIR = "/Users/ranjit/Home/filler-research/whisper-tiny-exp/train-exp/features_full"
UUID_RE = re.compile(r"^([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})_")
AUG_RE = re.compile(r"_(orig|aug\d_\w+)\.wav$")

ENCODER_FRAMES_PER_SEC = 50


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


@torch.inference_mode()
def encode_split(model, device, df, batch_size, keep_frames) -> dict:
    n = len(df)
    feats_out = np.empty((n, keep_frames, 384), dtype=np.float16)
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
            audio = whisper.pad_or_trim(audio)
            mel = whisper.log_mel_spectrogram(audio)  # (80, 3000)
            mels.append(mel)
            batch_durations.append(duration_s)
            vf = max(1, min(keep_frames, math.ceil(duration_s * ENCODER_FRAMES_PER_SEC)))
            batch_valid.append(vf)

        mel_batch = torch.stack(mels, dim=0).to(device)  # (B, 80, 3000)
        # Full 30s encoder context -> (B, 1500, 384). Keep only the head.
        full = model.encoder(mel_batch)
        head = full[:, :keep_frames, :].to(torch.float16).cpu().numpy()

        feats_out[batch_start:batch_end] = head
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
    ap.add_argument(
        "--keep-frames", type=int, default=60,
        help="how many encoder frames to keep per clip (50Hz). "
             "Default 60 = 1.2s; the dataset max duration is 1.11s.",
    )
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    device = pick_device()
    print(f"device = {device}")
    model = whisper.load_model("tiny", device=device)
    model.eval()
    print("loaded whisper-tiny encoder (native 30s context)")
    print(f"keep_frames = {args.keep_frames}  (= {args.keep_frames / 50:.2f}s of context)")

    for split in args.splits:
        csv_path = os.path.join(DATASET_DIR, f"{split}.csv")
        df = pd.read_csv(csv_path)
        if args.limit:
            df = df.head(args.limit)
        print(f"\n=== {split}  ({len(df)} rows) ===")
        t0 = time.perf_counter()
        data = encode_split(model, device, df, args.batch_size, args.keep_frames)
        dt = time.perf_counter() - t0
        out_path = os.path.join(OUT_DIR, f"{split}.npz")
        np.savez_compressed(out_path, **data)
        size_mb = os.path.getsize(out_path) / 1e6
        print(f"saved {out_path}  ({size_mb:.1f} MB)  elapsed={dt/60:.2f}min")


if __name__ == "__main__":
    main()
