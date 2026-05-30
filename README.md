# Filler Word Detection — ASR & Phonetic Experiments

Binary classification of short audio clips as **filler** ("uh", "um", "hmm", etc.) or **non-filler** using frozen acoustic encoders (Whisper-Tiny, DistilHuBERT) plus lightweight trained heads. Designed as a fast acoustic gate for real-time voice-agent pipelines (e.g. upstream of an end-of-turn detector).

---

## Repository structure

```
filler-word-detection-asr-phonetic-exp/
├── README.md                          this file
├── whisper-train-exp/                 Whisper-Tiny encoder experiments (v1–v5 + baselines)
│   ├── README.md                      full experiment log (recommended read)
│   ├── baseline/                      B1–B4 frozen-encoder + LR/MLP baselines
│   ├── baseline-4-run/                B4 packaged as a deployable train + predict CLI
│   ├── encoder-test/                  one-clip encoder inspection / visualization
│   ├── temporal-head/                 v5: 1D temporal CNN head on cached features
│   ├── onnx-exporter/                 ONNX export utilities
│   ├── logs/                          training run logs (v1–v4)
│   ├── train.py                       v1/v2: smart-turn-style fine-tune
│   ├── train_v4.py                    v4: sliced architecture + principled fixes
│   ├── train_head_only.py             v3: head-only on full 30s context features
│   └── precompute_full_window.py      precomputes 30s encoder features (used by v3/v5)
└── distilhubert-train-exp/            DistilHuBERT encoder experiments (B1–B4 + dh-v2)
    ├── README.md                      full experiment log
    ├── baseline/                      B1–B4 frozen-encoder + LR/MLP baselines
    ├── baseline-4-run/                B4 packaged as a deployable train + predict CLI
    └── train.py                       dh-v2: smart-turn-style head on frozen DistilHuBERT
```

---

## Dataset

```
dataset/
├── train.csv        40 520 rows  (balanced: 20 260 filler / 20 260 non-filler)
├── val.csv           8 684 rows  (balanced)
├── test.csv          8 684 rows  (balanced)
├── filler/           ~28 946 WAV files   label = 1
└── non_filler/       ~28 946 WAV files   label = 0
```

- **Format:** 16 kHz mono PCM 16-bit WAV
- **Duration:** sub-second; p50 ≈ 0.29 s, p99 ≈ 0.99 s, max 1.11 s
- **Augmentations:** 4 versions per source clip (`orig`, `aug1_noise`, `aug2_slow`, `aug3_fast`); all 4 stay within the same split (no augmentation leakage)
- **Splits:** UUID = session/call identifier; 2 164 UUIDs appear in more than one split, so a **UUID-disjoint test slice** (2 144 rows) is reported as the honest out-of-speaker metric

---

## Results summary

All numbers are AUC. **UUID-disjoint AUC** is the primary metric (out-of-speaker).

### Whisper-Tiny experiments

| Model | Approach | val AUC | test AUC | **disjoint AUC** |
|---|---|---|---|---|
| B1 | LR on mean_full frozen features | 0.8551 | 0.8634 | 0.8627 |
| B2 | MLP on mean_full frozen features | 0.8760 | 0.8777 | 0.8882 |
| B3 | LR on mean_masked frozen features | 0.8811 | 0.8795 | 0.8871 |
| **B4** | **MLP on mean_masked frozen features** | **0.9014** | **0.8976** | **0.9097** |
| v1 | Smart-turn head, 2-phase fine-tune (sliced 2s PE) | 0.8889 | 0.8813 | 0.8941 |
| v2 | Smart-turn head, head-only (sliced 2s PE) | 0.8888 | 0.8811 | 0.8920 |
| v3 | Smart-turn head, full 30s context (no PE slice) | 0.8953 | 0.8946 | 0.9036 |
| v4 | Sliced arch + encoder-level mask + energy mask | 0.8652 | 0.8652 | 0.8665 |
| v5 | 1D temporal CNN head on cached frozen features | 0.9000 | 0.8984 | 0.9103 |
| *ext* | 2D-CNN on raw mel (no encoder, trained from scratch) | — | **0.9449** | — |

### DistilHuBERT experiments

| Model | Approach | val AUC | test AUC | **disjoint AUC** |
|---|---|---|---|---|
| B1 | LR on mean_full frozen features | 0.8498 | 0.8530 | 0.8640 |
| B2 | MLP on mean_full frozen features | 0.8734 | 0.8652 | 0.8693 |
| B3 | LR on mean_masked frozen features | 0.8649 | 0.8615 | 0.8697 |
| **B4** | **MLP on mean_masked frozen features** | **0.8809** | **0.8740** | **0.8827** |
| dh-v2 | Smart-turn head, head-only, encoder frozen | 0.8876 | 0.8857 | 0.8855 |

### Cross-encoder comparison

| Encoder | B4 disjoint AUC | Smart-turn head | Temporal CNN head | Encoder forward (MPS, batch=32) |
|---|---|---|---|---|
| Whisper-Tiny | **0.9097** | 0.9036 (v3) | 0.9103 (v5) | ~50 ms / clip (30s window) |
| DistilHuBERT | 0.8827 | 0.8855 (dh-v2) | — | ~12 ms / clip (2s window) |
| 2D-CNN (raw mel) | — | — | **0.9449** test | ~0.5 ms / clip |

---

## Key findings

1. **Mask your pool, always.** Mean-pooling only over `valid_frames` (frames that cover real audio, not silence padding) beats full-sequence mean by +2.2 AUC on Whisper and +1.3 AUC on DistilHuBERT. Pool masking matters even when the encoder has its own `attention_mask`.

2. **Don't slice Whisper's positional embedding.** Cutting `max_source_positions` from 1500 → 100 to match a 2s window cost ~1.2 AUC (v2 vs v3). The pretrained positional representations are sensitive to truncation for short-clip tasks.

3. **Don't modify a frozen encoder's attention computation.** v4 added a key-padding mask to Whisper's frozen self-attention and regressed by 2 AUC vs v2. Pretrained attention weights are calibrated for the full token set; forcing softmax over a truncated key set pushes hidden states out-of-distribution.

4. **~0.91 is the ceiling for frozen-Whisper-Tiny-feature approaches.** B4 (masked-mean + 49K MLP) and v5 (1D temporal CNN, 420K params) both land at 0.91 disjoint AUC — a tie. The encoder has already mixed frequency × time through 4 self-attention layers; no downstream head architecture recovers that joint structure.

5. **The simplest model wins within each encoder family.** Across both Whisper and DistilHuBERT experiments, the winning approach is always `masked_mean → StandardScaler → 2-layer MLP`. Learned attention pools and temporal CNNs don't meaningfully improve over that.

6. **A from-scratch 2D-CNN on raw mel beats all frozen-encoder pipelines.** 0.9449 test AUC — ~4.5 AUC above Whisper B4, because it sees frequency × time structure that the encoder has already collapsed.

---

## Deployment recommendations

| Priority | Artifact | disjoint AUC | Why |
|---|---|---|---|
| **Best quality** | 2D-CNN on raw mel | ~0.9449 (test) | No encoder overhead; sees raw freq×time |
| **Best quality frozen-encoder** | Whisper-Tiny B4 | 0.9097 | Simple, small head (49K), easy to deploy |
| **Fastest inference** | DistilHuBERT B4 | 0.8827 | 6× faster encoder forward vs Whisper |

Both B4 models are packaged as standalone CLIs:
- Whisper-Tiny B4: [`whisper-train-exp/baseline-4-run/`](whisper-train-exp/baseline-4-run/)
- DistilHuBERT B4: [`distilhubert-train-exp/baseline-4-run/`](distilhubert-train-exp/baseline-4-run/)

---

## Quick start

```bash
# Activate your venv first, then pick a sub-experiment:

# --- Whisper-Tiny B4 (recommended frozen-encoder model) ---
cd whisper-train-exp/baseline-4-run
python train_baseline_4.py           # ~4 s; writes model/
python predict.py path/to/clip.wav   # single-clip prediction

# --- DistilHuBERT B4 (fastest frozen-encoder model) ---
cd distilhubert-train-exp/baseline-4-run
python train_baseline_4.py           # ~2 s; writes model/
python predict.py path/to/clip.wav

# --- Full Whisper experiment ladder (see whisper-train-exp/README.md) ---
cd whisper-train-exp
python baseline/precompute_features.py --splits val test train   # ~50 min
python baseline/baseline_eval.py                                 # ~10 s

# --- Full DistilHuBERT experiment ladder (see distilhubert-train-exp/README.md) ---
cd distilhubert-train-exp
python baseline/precompute_features.py --splits val test train   # ~10 min
python baseline/baseline_eval.py
```

---

## Environment

- macOS, Python 3.12, MPS (Apple Silicon) or CUDA
- PyTorch 2.12, HF transformers 5.8.1, openai-whisper 20250625
- soundfile 0.13.1, ONNX 1.21.0, onnxruntime 1.26.0, sklearn 1.8.0

---

## Further reading

- [`whisper-train-exp/README.md`](whisper-train-exp/README.md) — full experiment timeline with decision log (v1–v5)
- [`distilhubert-train-exp/README.md`](distilhubert-train-exp/README.md) — DistilHuBERT experiment log and cross-encoder analysis
- [`whisper-train-exp/temporal-head/README.md`](whisper-train-exp/temporal-head/README.md) — v5 temporal CNN architecture and motivation
- [`whisper-train-exp/onnx-exporter/onnx_convert.md`](whisper-train-exp/onnx-exporter/onnx_convert.md) — ONNX export notes
