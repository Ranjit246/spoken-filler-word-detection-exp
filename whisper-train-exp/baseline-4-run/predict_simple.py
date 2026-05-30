"""Filler / non-filler prediction. One function: predict(wav_path).

  >>> from predict import predict
  >>> predict("clip.wav")
  {'prediction': 'filler', 'probability': 0.91, 'duration_s': 0.535}

Encoder + scaler + MLP load once at import time. Call predict() any
number of times after that; only the per-clip encoder forward is paid.
"""

from __future__ import annotations

import json
import math
import os

import numpy as np
import torch
import torch.nn as nn
import whisper

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model")
ENCODER_FRAMES_PER_SEC = 50


class _MLP(nn.Module):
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


def _pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# --- Load model artifacts once at import time ---------------------------------

device = _pick_device()

with open(os.path.join(MODEL_DIR, "config.json")) as f:
    config = json.load(f)

encoder = whisper.load_model("tiny", device=device).eval().encoder

_scaler = np.load(os.path.join(MODEL_DIR, "scaler.npz"))
_scaler_mean = torch.from_numpy(_scaler["mean"]).to(device)
_scaler_scale = torch.from_numpy(_scaler["scale"]).to(device)

mlp = _MLP(config["in_dim"], config["hidden"], config["dropout"]).to(device)
mlp.load_state_dict(torch.load(os.path.join(MODEL_DIR, "mlp.pt"), map_location=device))
mlp.eval()


@torch.inference_mode()
def predict(wav_path: str) -> dict:
    """Classify a single 16 kHz mono WAV as filler or non-filler.

    Returns a dict:
        prediction:   "filler" or "non-filler"
        probability:  float in [0, 1] -- P(filler)
        duration_s:   float -- original clip duration before pad/trim
    """
    audio = whisper.load_audio(wav_path)
    duration_s = len(audio) / 16000.0
    mel = whisper.log_mel_spectrogram(whisper.pad_or_trim(audio)).unsqueeze(0).to(device)

    feats = encoder(mel).squeeze(0)  # (1500, 384)
    vf = max(1, min(1500, math.ceil(duration_s * ENCODER_FRAMES_PER_SEC)))
    pooled = feats[:vf].mean(dim=0)  # (384,)
    pooled = (pooled - _scaler_mean) / _scaler_scale

    prob = float(torch.sigmoid(mlp(pooled.unsqueeze(0))).item())
    label = "filler" if prob >= config["decision_threshold"] else "non-filler"
    return {"prediction": label, "probability": prob, "duration_s": duration_s}


if __name__ == "__main__":
    import sys
    if len(sys.argv) != 2:
        print("usage: python predict.py <wav_path>")
        sys.exit(1)
    print(predict(sys.argv[1]))
