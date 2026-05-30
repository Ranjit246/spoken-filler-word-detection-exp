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

# Predict on one or more WAVs
$PY predict.py path/to/clip.wav
$PY predict.py clip1.wav clip2.wav clip3.wav

# Override the 0.5 decision threshold (useful if you tune for precision)
$PY predict.py --threshold 0.4 clip.wav

# JSON output (for piping into other tools)
$PY predict.py --json clip.wav

# Force CPU (useful for latency measurement vs the default MPS / CUDA)
$PY predict.py --device cpu clip.wav
```

Output is a small table:

```
prediction   p(filler)   dur (s)  frames  path
---------------------------------------------------
filler          0.9132    0.535      27   clip1.wav
non-filler      0.0418    0.412      21   clip2.wav
```

## What the StandardScaler does (and why we need it)

`scaler.npz` holds two arrays of shape `(384,)`: a per-dimension `mean` and a per-dimension `scale`, computed on the **training set only**. Both at training and at inference time the pooled encoder feature is transformed by:

```
x_normalized[i] = (x[i] - mean[i]) / scale[i]
```

It's necessary because Whisper-Tiny's 384 output dimensions have wildly inconsistent statistics across clips. From the actual saved scaler in this model:

```
per-dim mean    min = -7.590   max = +4.430   median ≈ 0.025
per-dim scale   min =  0.259   max =  1.923   median ≈ 0.339
ratio max(scale) / min(scale) = 7.4x
```

Some dimensions sit tightly around zero with scale 0.26; others swing 7× wider. Some are centered at −7.6, others at +4.4. After `(x − mean) / scale` every dimension lands at mean ≈ 0, std ≈ 1 on training data — the regime `nn.Linear`'s default initialization assumes, where the MLP can spend its weights on actually learning the filler signal instead of correcting for input-scale mismatches.

**This step is non-negotiable at inference.** Skipping it would feed the MLP inputs hundreds of times bigger or smaller than it ever saw during training, and predictions would be garbage. That's why `scaler.npz` sits alongside `mlp.pt` in `model/` and is loaded together every time `predict.py` runs.

## Notes

- **Encoder is run at 30 s native context.** The audio is padded to 30 s by `whisper.pad_or_trim`; the masked mean pool keeps only the `⌈duration_s × 50⌉` frames that cover real audio, so silence-padding frames never enter the pooled vector.
- **Encoder weights match the openai-whisper tiny release.** No fine-tune, no slicing — the encoder is identical to what `whisper.load_model("tiny")` gives you off the shelf.
- **Trainable parameters: ~49 k.** Everything else (~8 M encoder params) is frozen.
- **CPU latency** per clip is roughly the cost of one Whisper-Tiny encoder forward at 30 s mel input — expect ~80–150 ms / clip on CPU, ~50 ms / clip on M-series MPS, including audio I/O.
- The first call pays a one-time ~3 s setup cost (loading the Whisper checkpoint). Keep the `FillerPredictor` alive across calls in any service that uses this.
