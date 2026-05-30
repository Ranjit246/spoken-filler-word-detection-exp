"""Precompute frozen DistilHuBERT features for the baseline.

Mirrors whisper-train-exp/baseline/precompute_features.py but with two
key differences:

  * DistilHuBERT takes raw 16 kHz waveform (not log-mel). We use a 2 s
    window (32000 samples) -- ample margin above the dataset's 1.11 s
    max clip duration, and 15x cheaper than Whisper's 30 s context.

  * DistilHuBERT natively supports `attention_mask`, so padded silence
    positions are excluded from self-attention by the model itself.
    No monkey-patching, no v4-style perturbations -- this is what
    Whisper's encoder was *missing*.

For each WAV we store:
  mean_full      (N, 768) -- mean over all 99 encoder output frames
  mean_masked    (N, 768) -- mean over only the first ceil(d*49.5) frames
  labels         (N,)
  duration_s     (N,)
  valid_frames   (N,)
  paths          (N,)
  uuids          (N,)

Output: one .npz per split under distilhubert-train-exp/baseline/features/<split>.npz
"""

from __future__ import annotations

import argparse
import math
import os
import re
import time

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from transformers import AutoFeatureExtractor, AutoModel

DATASET_DIR = "/Users/ranjit/Home/filler-research/asr-filler-exp/dataset"
OUT_DIR = "/Users/ranjit/Home/filler-research/asr-filler-exp/distilhubert-train-exp/baseline/features"
UUID_RE = re.compile(r"^([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})_")

MODEL_ID = "ntu-spml/distilhubert"
WINDOW_S = 2.0
SAMPLING_RATE = 16000
WINDOW_SAMPLES = int(WINDOW_S * SAMPLING_RATE)   # 32000
ENCODER_FRAMES_PER_SEC = 49.5                    # measured: 99 frames per 2 s
ENCODER_FRAMES_PER_WINDOW = 99                   # actual model output for 2 s input
HIDDEN_SIZE = 768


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


def csv_to_disk_path(csv_path: str) -> str:
    """CSV uses 'filler_mel/<f>.wav'; on disk the dir is 'filler/<f>.wav'."""
    folder, fname = csv_path.split("/", 1)
    folder = folder.replace("_mel", "")
    return os.path.join(DATASET_DIR, folder, fname)


@torch.inference_mode()
def encode_split(model, feature_extractor, device, df, batch_size):
    n = len(df)
    mean_full = np.empty((n, HIDDEN_SIZE), dtype=np.float32)
    mean_masked = np.empty((n, HIDDEN_SIZE), dtype=np.float32)
    durations = np.empty(n, dtype=np.float32)
    valid_frames = np.empty(n, dtype=np.int32)

    paths = df["path"].tolist()
    disk_paths = [csv_to_disk_path(p) for p in paths]

    t0 = time.perf_counter()
    last_log = t0

    for batch_start in range(0, n, batch_size):
        batch_end = min(batch_start + batch_size, n)
        idxs = list(range(batch_start, batch_end))

        # Load + pad/trim each clip's audio
        audios = []
        batch_durations = []
        batch_valid = []
        for i in idxs:
            audio, sr = sf.read(disk_paths[i], dtype="float32")
            assert sr == SAMPLING_RATE, f"unexpected sr {sr} for {disk_paths[i]}"
            duration_s = float(len(audio) / SAMPLING_RATE)
            if len(audio) > WINDOW_SAMPLES:
                audio = audio[:WINDOW_SAMPLES]
                duration_s = WINDOW_S
            audios.append(audio)
            batch_durations.append(duration_s)
            vf = max(1, min(
                ENCODER_FRAMES_PER_WINDOW,
                math.ceil(duration_s * ENCODER_FRAMES_PER_SEC),
            ))
            batch_valid.append(vf)

        # Feature extractor pads to longest (which we pad ourselves to
        # WINDOW_SAMPLES below so all batches have a consistent shape).
        inputs = feature_extractor(
            audios,
            sampling_rate=SAMPLING_RATE,
            return_tensors="pt",
            padding="max_length",
            max_length=WINDOW_SAMPLES,
            truncation=True,
            return_attention_mask=True,
        )
        input_values = inputs["input_values"].to(device)
        attention_mask = inputs["attention_mask"].to(device)

        out = model(input_values=input_values, attention_mask=attention_mask)
        feats = out.last_hidden_state  # (B, T_out, 768) where T_out ~= 99

        T_out = feats.size(1)
        # mean_full
        mf = feats.mean(dim=1)  # (B, 768)
        # mean_masked: average over the first valid_frames frames
        batch_valid_capped = [min(v, T_out) for v in batch_valid]
        max_vf = max(batch_valid_capped)
        mask = torch.zeros((feats.size(0), max_vf), dtype=feats.dtype, device=device)
        for j, vf in enumerate(batch_valid_capped):
            mask[j, :vf] = 1.0
        denom = torch.tensor(batch_valid_capped, dtype=feats.dtype, device=device).unsqueeze(1)
        mm = (feats[:, :max_vf, :] * mask.unsqueeze(-1)).sum(dim=1) / denom

        mean_full[batch_start:batch_end] = mf.detach().cpu().numpy()
        mean_masked[batch_start:batch_end] = mm.detach().cpu().numpy()
        durations[batch_start:batch_end] = np.asarray(batch_durations, dtype=np.float32)
        valid_frames[batch_start:batch_end] = np.asarray(batch_valid_capped, dtype=np.int32)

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["val", "test", "train"])
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None, help="cap rows per split (smoke tests)")
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    device = pick_device()
    print(f"device = {device}")
    print(f"model  = {MODEL_ID}")
    print(f"window = {WINDOW_S}s ({WINDOW_SAMPLES} samples), ~{ENCODER_FRAMES_PER_WINDOW} frames/clip")

    feature_extractor = AutoFeatureExtractor.from_pretrained(MODEL_ID)
    model = AutoModel.from_pretrained(MODEL_ID).to(device).eval()
    print(f"hidden_size = {model.config.hidden_size}, num_layers = {model.config.num_hidden_layers}, "
          f"params = {sum(p.numel() for p in model.parameters()):,}")

    for split in args.splits:
        csv_path = os.path.join(DATASET_DIR, f"{split}.csv")
        df = pd.read_csv(csv_path)
        if args.limit:
            df = df.head(args.limit)
        print(f"\n=== {split}  ({len(df)} rows) ===")
        t0 = time.perf_counter()
        data = encode_split(model, feature_extractor, device, df, args.batch_size)
        dt = time.perf_counter() - t0
        out_path = os.path.join(OUT_DIR, f"{split}.npz")
        np.savez_compressed(out_path, **data)
        size_mb = os.path.getsize(out_path) / 1e6
        print(f"saved {out_path}  ({size_mb:.1f} MB)  elapsed={dt/60:.2f}min")


if __name__ == "__main__":
    main()
