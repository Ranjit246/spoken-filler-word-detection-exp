"""Run filler / non-filler prediction on one or more WAV files.

Pipeline (matches the training preprocessing in precompute_features.py):

  WAV (16 kHz mono)
    -> whisper.load_audio
    -> whisper.pad_or_trim (30s = 480_000 samples)
    -> whisper.log_mel_spectrogram (80, 3000)
    -> openai-whisper tiny encoder (frozen) -> (1500, 384)
    -> mean over the first max(1, ceil(duration_s * 50)) frames -> (384,)
    -> sklearn StandardScaler (loaded from model/scaler.npz)
    -> torch MLP (loaded from model/mlp.pt) -> sigmoid -> probability

Usage:
  python predict.py path/to/clip.wav
  python predict.py clip1.wav clip2.wav clip3.wav
  python predict.py --threshold 0.4 clip.wav
  python predict.py --model-dir other_model_dir clip.wav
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
import whisper

DEFAULT_MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model")
ENCODER_FRAMES_PER_SEC = 50


class MLP(nn.Module):
    """Must mirror train_baseline_4.MLP exactly."""

    def __init__(self, in_dim: int, hidden: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class FillerPredictor:
    """Loads the encoder + scaler + MLP once and predicts on batches of WAVs."""

    def __init__(self, model_dir: str, device: str | None = None):
        self.model_dir = model_dir
        with open(os.path.join(model_dir, "config.json")) as f:
            self.config = json.load(f)

        self.device = device or self._pick_device()
        print(f"[init] device = {self.device}", flush=True)

        # Encoder (frozen)
        t0 = time.perf_counter()
        whisper_model = whisper.load_model("tiny", device=self.device)
        whisper_model.eval()
        self.encoder = whisper_model.encoder
        print(f"[init] loaded whisper-tiny encoder in {time.perf_counter() - t0:.1f}s", flush=True)

        # Scaler
        scaler_npz = np.load(os.path.join(model_dir, "scaler.npz"))
        self.scaler_mean = torch.from_numpy(scaler_npz["mean"]).to(self.device)
        self.scaler_scale = torch.from_numpy(scaler_npz["scale"]).to(self.device)

        # MLP
        self.mlp = MLP(
            in_dim=self.config["in_dim"],
            hidden=self.config["hidden"],
            dropout=self.config["dropout"],
        ).to(self.device)
        self.mlp.load_state_dict(torch.load(os.path.join(model_dir, "mlp.pt"), map_location=self.device))
        self.mlp.eval()

    @staticmethod
    def _pick_device() -> str:
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    @torch.inference_mode()
    def predict_batch(self, wav_paths: list[str]) -> list[dict]:
        mels = []
        durations_s = []
        valid_frames = []
        for p in wav_paths:
            audio = whisper.load_audio(p)
            duration_s = len(audio) / 16000.0
            durations_s.append(duration_s)
            audio = whisper.pad_or_trim(audio)
            mel = whisper.log_mel_spectrogram(audio)  # (80, 3000)
            mels.append(mel)
            vf = max(1, min(1500, math.ceil(duration_s * ENCODER_FRAMES_PER_SEC)))
            valid_frames.append(vf)

        mel_batch = torch.stack(mels, dim=0).to(self.device)  # (B, 80, 3000)
        feats = self.encoder(mel_batch)  # (B, 1500, 384)

        # Masked mean pool: average only the first valid_frames of each row.
        max_vf = max(valid_frames)
        mask = torch.zeros((feats.size(0), max_vf), dtype=feats.dtype, device=self.device)
        for i, vf in enumerate(valid_frames):
            mask[i, :vf] = 1.0
        denom = torch.tensor(valid_frames, dtype=feats.dtype, device=self.device).unsqueeze(1)
        pooled = (feats[:, :max_vf, :] * mask.unsqueeze(-1)).sum(dim=1) / denom  # (B, 384)

        pooled = (pooled - self.scaler_mean) / self.scaler_scale
        logits = self.mlp(pooled)  # (B,)
        probs = torch.sigmoid(logits).cpu().numpy().tolist()

        threshold = self.config.get("decision_threshold", 0.5)
        out = []
        for path, dur, vf, p in zip(wav_paths, durations_s, valid_frames, probs):
            label = self.config["label_meaning"]["1"] if p >= threshold else self.config["label_meaning"]["0"]
            out.append({
                "path": path,
                "duration_s": round(float(dur), 4),
                "valid_frames": int(vf),
                "probability_filler": round(float(p), 6),
                "prediction": label,
            })
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wavs", nargs="+", help="one or more 16 kHz mono WAV files")
    ap.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    ap.add_argument("--threshold", type=float, default=None,
                    help="override the decision threshold from config.json")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--device", default=None, help="cpu | mps | cuda (auto-detect by default)")
    ap.add_argument("--json", action="store_true", help="print results as JSON instead of a table")
    args = ap.parse_args()

    missing = [p for p in args.wavs if not os.path.isfile(p)]
    if missing:
        raise SystemExit(f"missing files: {missing}")

    predictor = FillerPredictor(args.model_dir, device=args.device)
    if args.threshold is not None:
        predictor.config["decision_threshold"] = args.threshold
        print(f"[init] threshold overridden to {args.threshold}", flush=True)

    all_results = []
    t0 = time.perf_counter()
    for i in range(0, len(args.wavs), args.batch_size):
        batch = args.wavs[i : i + args.batch_size]
        all_results.extend(predictor.predict_batch(batch))
    elapsed = time.perf_counter() - t0
    print(f"[done] predicted {len(args.wavs)} clip(s) in {elapsed:.2f}s "
          f"({len(args.wavs) / elapsed:.1f} clips/s)\n", flush=True)

    if args.json:
        print(json.dumps(all_results, indent=2))
        return

    # Tabular output
    header = f"{'prediction':<12} {'p(filler)':>10} {'dur (s)':>8} {'frames':>7}  path"
    print(header)
    print("-" * (len(header) + 50))
    for r in all_results:
        print(
            f"{r['prediction']:<12} {r['probability_filler']:>10.4f} "
            f"{r['duration_s']:>8.3f} {r['valid_frames']:>7d}  {r['path']}"
        )


if __name__ == "__main__":
    main()
