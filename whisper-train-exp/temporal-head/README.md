# Temporal CNN head on frozen Whisper-Tiny features

A 1D-CNN head over `(T=60, D=384)` frozen-Whisper outputs. Built to test whether the ~0.91 disjoint-AUC ceiling we hit with `mean_masked + MLP` (B4) and `attention-pool + MLP` (v2 / v3 smart-turn-style) is actually a property of the data, or just a property of *pool-then-classify* architectures.

## Why this might break through

Filler vs. non-filler distinction is largely a **temporal-shape** problem: "uh" has a soft envelope, words have sharper consonant onsets and multi-syllable structure. Any head that collapses `(T, D)` to a single vector by pooling **literally erases that signal**. Conv1d + MaxPool1d preserves it.

The most informative data point comes from outside the frozen-encoder experiments: the 2D-CNN trained from scratch on mel ([../../../cnn/model-test.ipynb](../../../cnn/model-test.ipynb)) hits **0.9449 test AUC** — 4.7 AUC above Whisper-Tiny B4's 0.8976. Same dataset, same splits. The only architectural difference is that the CNN keeps temporal structure through stacked conv + max-pool, while B4 pools the time axis to one vector before classifying.

So the experiment: take Whisper's pretrained per-frame features (better than raw mel for each individual frame) and run a CNN-shaped head over the time axis. If we land at ≥0.94 disjoint AUC the hypothesis is confirmed.

## Architecture

```
input  (B, T=60, D=384)        # cached features from precompute_full_window.py
  -> mask positions >= valid_frames to 0     (a la mean_masked baseline)
  -> transpose to (B, D=384, T=60)            (Conv1d expects channels, time)
  -> Conv1d(384, 256, k=3) + BN + GELU
  -> Conv1d(256, 128, k=3) + BN + GELU
  -> MaxPool1d(2)                              -> (B, 128, 30)
  -> Conv1d(128,  64, k=3) + BN + GELU
  -> MaxPool1d(2)                              -> (B, 64, 15)
  -> AdaptiveAvgPool1d(1)                      -> (B, 64)
  -> Dropout(0.3) + Linear(64, 1)              -> (B,)
sigmoid -> probability
```

Trainable parameters: ~420 K (similar order to the smart-turn head; an order of magnitude less than the user's mel-CNN at 3.3 M). Loss: `BCEWithLogits` with per-batch dynamic `pos_weight`, matching the smart-turn convention used elsewhere in this repo.

## How to run

```bash
PY=/Users/ranjit/Home/filler-research/venv/bin/python
cd /Users/ranjit/Home/filler-research/asr-filler-exp/whisper-train-exp

# Prereq: features_full/{train,val,test}.npz must exist
# (already populated by precompute_full_window.py during the v3 experiment)

$PY temporal-head/train_temporal_head.py --run-name v5_temporal
```

Training is fast — all 30 epochs on cached features in ~2 minutes. Output:
- `temporal-head/runs/<run-name>/model.pt` -- head state dict + config
- `temporal-head/runs/<run-name>/summary.json` -- val / test / disjoint metrics + per-aug + history

## What to compare against

| Approach | Pool / head | Trainable | val AUC | test AUC | disjoint AUC |
|---|---|---|---|---|---|
| B4 (winner so far)              | masked mean → 2-layer MLP             | 49 K  | 0.9014 | 0.8976 | **0.9097** |
| v2 (smart-turn, sliced encoder) | learned att-pool → 3-layer MLP        | 214 K | 0.8888 | 0.8811 | 0.8920 |
| v3 (smart-turn, full encoder)   | learned att-pool → 3-layer MLP        | 214 K | 0.8953 | 0.8946 | 0.9036 |
| **v5 (this)**                   | **Conv1d × 3 → adaptive pool → linear** | **420 K** | *?* | *?* | *?* |
| 2D-CNN on raw mel (reference)   | end-to-end conv stack                 | 3.3 M | — | **0.9449** | — |

Interpretation rules:

- **v5 disjoint AUC > 0.91**: temporal structure was the limit, hypothesis confirmed. The pool-then-classify family was the wrong shape.
- **v5 disjoint AUC ≈ 0.91**: temporal info isn't the bottleneck either. Something deeper limits Whisper's features for this task; maybe the encoder's frame-level outputs are too smoothed for short-clip classification.
- **v5 disjoint AUC ≥ 0.94**: matches or beats the from-scratch CNN. The deployable artifact becomes "frozen Whisper-Tiny + temporal CNN head" — small, fast, and reuses the cached-features pipeline.

## Why this isn't just "the user's CNN with extra steps"

Two important differences from the from-scratch 2D-CNN:

1. **Input is pretrained features, not raw mel.** Each frame is a 384-d vector that's already been through a Whisper encoder layer — closer to a phoneme-level representation than to spectrogram bins. The conv stack operates over time, not over a 2D mel image.
2. **Far less trainable capacity** (420 K vs 3.3 M). If this hits >0.94 with ~10× fewer trainable params, that's evidence the pretrained features carry richer per-frame information than raw mel does.

If v5 lands at 0.94 with 420 K trainable params, that's the artifact to ship: small head, frozen encoder (export once to ONNX), cached-features pipeline for training, drop-in replacement for B4 with 4+ AUC improvement.
