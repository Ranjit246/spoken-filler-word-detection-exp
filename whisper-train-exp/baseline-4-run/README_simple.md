# Baseline B4 — runnable

The B4 model from the main [README](../../README.md) packaged as a standalone train + predict CLI.

**Architecture:** frozen Whisper-Tiny encoder (30 s native context) → masked mean pool over valid frames → `StandardScaler` → 2-layer torch MLP (`Linear(384→128) → GELU → Dropout(0.3) → Linear(128→1)`) → sigmoid.

**Metrics from the original baseline run (target to match on retraining):**

| Slice | acc | f1 | AUC |
|---|---|---|---|
| val               | 0.8122 | 0.8133 | **0.9014** |
| test (full)       | 0.8139 | 0.8133 | **0.8976** |
| test (UUID-disjoint) | 0.8335 | 0.8124 | **0.9097** |

## Files

```
baseline-4-run/
├── README.md                  this file
├── train_baseline_4.py        retrain B4 from cached features, save model artifacts
├── predict.py                 CLI: WAV path(s) -> probability + label
└── model/                     written by train_baseline_4.py
    ├── scaler.npz             StandardScaler mean / scale arrays
    ├── mlp.pt                 torch state_dict for the 2-layer MLP
    ├── config.json            hyperparams + feature dim + decision threshold
    └── metrics.json           val / test / disjoint metrics from this re-run
```

## How to use

```bash
PY=/Users/ranjit/Home/filler-research/venv/bin/python

# (one-time) retrain. Reads ../features/{train,val,test}.npz, writes model/
$PY train_baseline_4.py

# Predict on a single WAV from the CLI
$PY predict.py path/to/clip.wav
# -> {'prediction': 'filler', 'probability': 0.9132, 'duration_s': 0.535}
```

Or use it as a library:

```python
from predict import predict

result = predict("path/to/clip.wav")
# {'prediction': 'filler', 'probability': 0.9132, 'duration_s': 0.535}
```

The encoder + scaler + MLP load once at import time. Subsequent `predict()` calls
pay only the per-clip encoder forward (~80 ms on CPU, ~50 ms on MPS).

## Notes

- **Encoder is run at 30 s native context.** The audio is padded to 30 s by `whisper.pad_or_trim`; the masked mean pool keeps only the `⌈duration_s × 50⌉` frames that cover real audio, so silence-padding frames never enter the pooled vector.
- **Encoder weights match the openai-whisper tiny release.** No fine-tune, no slicing — the encoder is identical to what `whisper.load_model("tiny")` gives you off the shelf.
- **Trainable parameters: ~49 k.** Everything else (~8 M encoder params) is frozen.
- **CPU latency** per clip is roughly the cost of one Whisper-Tiny encoder forward at 30 s mel input — expect ~80–150 ms / clip on CPU, ~50 ms / clip on M-series MPS, including audio I/O.
- The first call pays a one-time ~3 s setup cost (loading the Whisper checkpoint). Keep the `FillerPredictor` alive across calls in any service that uses this.
