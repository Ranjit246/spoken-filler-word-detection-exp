# DistilHuBERT B4 — runnable

The winning DistilHuBERT baseline (MLP on `mean_masked` frozen features) packaged as a standalone train + predict CLI.

**Architecture:** frozen DistilHuBERT encoder (2 layers, hidden 768, ~23 M params) → 2 s window with native `attention_mask` → masked mean pool over valid frames → `StandardScaler` → 2-layer torch MLP (`Linear(768→128) → GELU → Dropout(0.3) → Linear(128→1)`) → sigmoid.

**Metrics (this run):**

| Slice | acc | f1 | AUC |
|---|---|---|---|
| val               | 0.7930 | 0.7919 | **0.8809** |
| test (full)       | 0.7878 | 0.7888 | **0.8740** |
| test (UUID-disjoint) | 0.7920 | 0.7687 | **0.8827** |

For reference, the Whisper-Tiny B4 from `../../whisper-train-exp/baseline-4-run/` lands at **0.9097** disjoint AUC — DistilHuBERT loses by 2.7 AUC but encodes ~6× faster.

## Files

```
baseline-4-run/
├── README.md                  this file
├── train_baseline_4.py        retrain B4 from cached features, save model artifacts
├── predict.py                 single-function predict(wav_path)
└── model/                     written by train_baseline_4.py
    ├── scaler.npz             StandardScaler mean / scale (768-dim)
    ├── mlp.pt                 torch state_dict for the 2-layer MLP
    ├── config.json            hyperparams + feature dim + decision threshold
    └── metrics.json           val / test / disjoint metrics from this re-run
```

## How to use

```bash
PY=/Users/ranjit/Home/filler-research/venv/bin/python

# (one-time) retrain. Reads ../baseline/features/{train,val,test}.npz, writes model/
$PY train_baseline_4.py

# Predict on a single WAV from the CLI
$PY predict.py path/to/clip.wav
# -> {'prediction': 'filler', 'probability': 0.7183, 'duration_s': 0.535}
```

Or as a library — one function:

```python
from predict import predict

predict("clip.wav")
# {'prediction': 'filler', 'probability': 0.7183, 'duration_s': 0.535}
```

The DistilHuBERT encoder + scaler + MLP load once at import. Subsequent `predict()` calls pay only the per-clip encoder forward (~12 ms on MPS, ~30–60 ms on CPU).

## What's different vs Whisper-Tiny B4

| | Whisper-Tiny B4 | **DistilHuBERT B4** |
|---|---|---|
| Encoder       | openai-whisper tiny (frozen) | ntu-spml/distilhubert (frozen) |
| Encoder params | ~7.7 M | ~23.5 M |
| Encoder layers | 4 | 2 |
| Hidden dim    | 384 | 768 |
| Input         | log-mel (80, 3000) at 30 s context | raw waveform 32000 samples @ 16 kHz |
| Window        | 30 s native (assert-enforced) | 2 s with native `attention_mask` |
| Encoder forward | ~80 ms CPU / 50 ms MPS | ~30 ms CPU / 12 ms MPS |
| disjoint AUC  | **0.9097** | 0.8827 |
| Trainable head params | 49 K | 99 K |

DistilHuBERT's native `attention_mask` handling means padded silence never enters self-attention — which is exactly what Whisper's encoder couldn't do (and what we tried and failed to retrofit in v4 of the Whisper experiments). The trade-off: DistilHuBERT's 2-layer distillation target loses about 2.7 AUC of quality vs Whisper-Tiny, in exchange for ~6× faster encoder forward.
