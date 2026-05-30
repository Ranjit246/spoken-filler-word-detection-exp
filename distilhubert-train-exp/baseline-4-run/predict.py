"""Filler / non-filler prediction using frozen DistilHuBERT features.

  >>> from predict import predict
  >>> predict("clip.wav")
  {'prediction': 'filler', 'probability': 0.91, 'duration_s': 0.535}

DistilHuBERT + scaler + MLP load once at import time. Each predict() call
pays one encoder forward (~12 ms on MPS, ~30-60 ms on CPU).

Pipeline (mirrors precompute_features.py exactly so train and inference
see the same feature space):

  WAV (16 kHz mono)
    -> soundfile.read
    -> pad/trim to 2s window (32000 samples)
    -> Wav2Vec2FeatureExtractor (with attention_mask)
    -> DistilHuBERT encoder (frozen)         -> (1, 99, 768)
    -> mean over the first ceil(d * 49.5) frames  -> (768,)
    -> StandardScaler (from model/scaler.npz)
    -> 2-layer MLP (from model/mlp.pt)       -> sigmoid -> probability
"""

from __future__ import annotations

import json
import math
import os

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
from transformers import AutoFeatureExtractor, AutoModel

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model")
MODEL_ID = "ntu-spml/distilhubert"
SAMPLING_RATE = 16000
WINDOW_S = 2.0
WINDOW_SAMPLES = int(WINDOW_S * SAMPLING_RATE)
ENCODER_FRAMES_PER_SEC = 49.5
ENCODER_FRAMES_PER_WINDOW = 99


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

feature_extractor = AutoFeatureExtractor.from_pretrained(MODEL_ID)
encoder = AutoModel.from_pretrained(MODEL_ID).to(device).eval()

_scaler = np.load(os.path.join(MODEL_DIR, "scaler.npz"))
_scaler_mean = torch.from_numpy(_scaler["mean"]).to(device)
_scaler_scale = torch.from_numpy(_scaler["scale"]).to(device)

mlp = _MLP(config["in_dim"], config["hidden"], config["dropout"]).to(device)
mlp.load_state_dict(torch.load(os.path.join(MODEL_DIR, "mlp.pt"), map_location=device))
mlp.eval()


@torch.inference_mode()
def predict(wav_path: str) -> dict:
    """Classify a single 16 kHz mono WAV as filler or non-filler.

    Returns:
        prediction:   "filler" or "non-filler"
        probability:  float in [0, 1] -- P(filler)
        duration_s:   float -- original clip duration before pad/trim
    """
    audio, sr = sf.read(wav_path, dtype="float32")
    assert sr == SAMPLING_RATE, f"expected {SAMPLING_RATE} Hz, got {sr}"
    duration_s = float(len(audio) / sr)
    if len(audio) > WINDOW_SAMPLES:
        audio = audio[:WINDOW_SAMPLES]
        duration_s = WINDOW_S

    inputs = feature_extractor(
        [audio],
        sampling_rate=SAMPLING_RATE,
        return_tensors="pt",
        padding="max_length",
        max_length=WINDOW_SAMPLES,
        truncation=True,
        return_attention_mask=True,
    )
    input_values = inputs["input_values"].to(device)
    attention_mask = inputs["attention_mask"].to(device)

    feats = encoder(input_values=input_values, attention_mask=attention_mask).last_hidden_state
    feats = feats.squeeze(0)  # (T_out, 768)
    T_out = feats.size(0)

    vf = max(1, min(T_out, math.ceil(duration_s * ENCODER_FRAMES_PER_SEC)))
    pooled = feats[:vf].mean(dim=0)  # (768,)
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
