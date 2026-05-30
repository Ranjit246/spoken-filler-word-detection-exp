# DistilHuBERT Filler Detection Experiments

Same task as the Whisper-Tiny experiments — binary filler / non-filler classification on sub-second WAVs — but with **DistilHuBERT** ([`ntu-spml/distilhubert`](https://huggingface.co/ntu-spml/distilhubert)) as the frozen acoustic encoder. The structure mirrors [`../whisper-train-exp/`](../whisper-train-exp/) exactly: `baseline/` runs the four B1..B4 frozen-encoder + linear / MLP combinations, and `baseline-4-run/` packages the winner as a deployable train + predict CLI.

**Headline:** DistilHuBERT-B4 hits **0.8827 disjoint AUC**, and a smart-turn-style head on the same frozen encoder (`dh-v2`) lands at **0.8855** — essentially a tie. Both are **2.7 AUC below Whisper-Tiny-B4's 0.9097**, and ~6 AUC below the from-scratch 2D-CNN on raw mel (0.9449 test AUC). In exchange, the DistilHuBERT encoder forward is **~6× faster** than Whisper-Tiny (94 clips/s on MPS vs Whisper's 17 clips/s, both batched).

---

## Why DistilHuBERT for this task

Three reasons it was worth trying after the Whisper experiments wrapped:

1. **Native `attention_mask` support.** DistilHuBERT's HF model accepts `attention_mask` and routes it through every self-attention layer — exactly the thing Whisper's encoder doesn't do (and the thing we tried + failed to retrofit in `train_v4.py`). With DistilHuBERT the encoder *itself* excludes padded silence positions; no monkey-patching needed.
2. **2 s window is native, not surgical.** Whisper's encoder asserts a 30 s input shape; getting it to use a 2 s context required slicing the positional embedding (which proved costly — see v1/v2 results upstream). DistilHuBERT is variable-length by design.
3. **Designed for short utterances.** HuBERT-base was pretrained on LibriSpeech-style utterances, and DistilHuBERT is its distilled 2-layer student. Sub-second clips are closer to its training distribution than Whisper's 30 s clips.

The empirical answer: **2 of 3 advantages did *not* translate into a quality win.** DistilHuBERT is faster but produces noticeably weaker representations for this binary task. Whisper-Tiny's larger, more thoroughly pretrained encoder still wins on quality.

---

## Dataset

Shared with the Whisper experiments at [`../dataset/`](../dataset/) (same train.csv / val.csv / test.csv / filler/ / non_filler/). All scripts here point at that location — no duplication. See [`../whisper-train-exp/README.md`](../whisper-train-exp/README.md#dataset) for the full dataset description (40 520 / 8 684 / 8 684 rows, balanced, 4 augmentations per source segment, durations p99 0.99 s, max 1.11 s).

---

## Repository layout

```
distilhubert-train-exp/                       (this directory)
├── README.md                                 (this file)
├── baseline/                                 Steps 1 & 2 — split audit + baseline trainer
│   ├── verify_splits.py                      Step 1 — UUID-leakage audit (same as whisper's)
│   ├── precompute_features.py                Step 2a — DistilHuBERT + pooled vectors
│   ├── baseline_eval.py                      Step 2b — LR / MLP baselines (B1..B4)
│   ├── precompute.log
│   ├── baseline_eval.log
│   ├── baseline_results.json                 val / test / disjoint metrics for B1..B4
│   └── features/                             pooled vectors used by the baseline
│       ├── train.npz                         (40520, 768) mean_full + mean_masked + meta
│       ├── val.npz                           (8684, 768)
│       └── test.npz                          (8684, 768)
├── baseline-4-run/                           B4 packaged as a runnable train + predict CLI
│   ├── README.md
│   ├── train_baseline_4.py
│   ├── predict.py
│   └── model/                                StandardScaler + MLP weights + config
├── train.py                                  Smart-turn-style head on frozen DistilHuBERT (dh-v2)
└── runs/
    └── v2_headonly/                          head state_dict + summary.json (dh-v2 result)
```

---

## Quick start

```bash
PY=/Users/ranjit/Home/filler-research/venv/bin/python
cd /Users/ranjit/Home/filler-research/asr-filler-exp/distilhubert-train-exp

# 1. Split sanity check (identical to whisper's audit -- same dataset, same UUIDs)
$PY baseline/verify_splits.py

# 2. Baseline: frozen DistilHuBERT + LR/MLP on mean_full / mean_masked
$PY baseline/precompute_features.py --splits val test train   # ~10 min on MPS (~94 clips/s)
$PY baseline/baseline_eval.py                                 # ~10 s; writes baseline/baseline_results.json

# 3. B4 (the winner) as a runnable predictor
$PY baseline-4-run/train_baseline_4.py                        # ~2 s; writes baseline-4-run/model/
$PY baseline-4-run/predict.py path/to/clip.wav                # single-clip prediction

# 4. Smart-turn-style head end-to-end (encoder frozen) -- dh-v2
$PY train.py --run-name v2_headonly --epochs 5 --batch-size 64 --num-workers 4   # ~50 min on MPS
```

---

## Results

All numbers are AUC. The **UUID-disjoint test slice** is the honest out-of-speaker number — same 2 144 rows we used in the Whisper experiments.

### Headline table

| # | Approach | Pool | Encoder | Head trainable | val AUC | test AUC | **uuid-disjoint AUC** |
|---|---|---|---|---|---|---|---|
| B1 | Logistic regression on frozen features | mean over all 99 frames (full) | DistilHuBERT 2s, frozen, attn_mask | — | 0.8498 | 0.8530 | 0.8640 |
| B2 | 2-layer MLP on frozen features         | mean over all 99 frames (full) | DistilHuBERT 2s, frozen, attn_mask | 99 K | 0.8734 | 0.8652 | 0.8693 |
| B3 | Logistic regression on frozen features | mean over valid frames only     | DistilHuBERT 2s, frozen, attn_mask | — | 0.8649 | 0.8615 | 0.8697 |
| **B4** | **2-layer MLP on frozen features** | **mean over valid frames only** | **DistilHuBERT 2s, frozen, attn_mask** | **99 K** | **0.8809** | **0.8740** | **0.8827** |
| dh-v2 | Smart-turn head (learned att-pool + 3-layer MLP), encoder frozen | learned att-pool over 99 frames (masked) | DistilHuBERT 2s, frozen, attn_mask | 411 K | 0.8876 | 0.8857 | **0.8855** |

The smart-turn-style head (`train.py --run-name v2_headonly`) **slightly edges out B4** on DistilHuBERT — +0.003 disjoint AUC, +0.007 val AUC. Within noise, but in the *opposite* direction from the Whisper experiments where every smart-turn variant lost to B4. The plausible reason: Whisper's frozen features were already "saturated" by mean-pool; DistilHuBERT's 2-layer distilled features still have enough residual structure for a learned attention pool to extract a hair more. Net: dh-v2 is at most a draw with B4, simpler is still essentially right.

### vs Whisper-Tiny

| Model | mean_full disjoint AUC | mean_masked disjoint AUC | Δ (masked − full) |
|---|---|---|---|
| Whisper-Tiny (no encoder attention mask)       | 0.8882 | **0.9097** | +0.0215 |
| DistilHuBERT (native encoder `attention_mask`) | 0.8693 | **0.8827** | +0.0134 |

The mean_masked vs mean_full gap is **~40% smaller** for DistilHuBERT (1.3 AUC vs Whisper's 2.2 AUC). That confirms encoder-level attention masking *does* take some of the burden off pool masking — but **not all of it.** Even with encoder masking, padding-position outputs still dilute the pooled vector if you mean-pool the full sequence; you still want to pool only over valid frames.

So both findings simultaneously:

- DistilHuBERT's encoder-level masking does ~40% of pool-level masking's job for free.
- Pool-level masking still adds another 1.3 AUC on top.

Best to use both — which is what B4 does.

---

## Decisions and reasoning specific to DistilHuBERT

| Decision | Reason |
|---|---|
| Use 2 s window, not 30 s. | Clip p99 is 0.99 s; 2 s gives margin without paying for ~15× more compute. DistilHuBERT supports variable length so we don't have to fight an assert (unlike Whisper). |
| `do_normalize=False` (Wav2Vec2FeatureExtractor default). | DistilHuBERT was pretrained without per-clip waveform normalization; matching the pretrained preprocessing is the right call. |
| Use HF `AutoModel.from_pretrained("ntu-spml/distilhubert")`. | One-line load; native `attention_mask` support; HF's `HubertModel.forward` properly propagates the mask through every layer. |
| Compute both `mean_full` and `mean_masked` even though encoder masking is on. | Cheap (one forward, two reductions). Empirically confirmed that pool masking still adds 1.3 AUC on top of encoder masking — a useful data point for anyone replicating this. |
| Same MLP architecture (Linear→GELU→Dropout(0.3)→Linear) as Whisper B4. | Apples-to-apples comparison; the only architectural change should be the encoder. The MLP auto-detects `in_dim` from the feature shape (768 vs 384). |

---

## Hardware / throughput

- macOS Darwin 25.x, Python 3.12, MPS backend
- DistilHuBERT encoder forward @ 2 s, batch=32: **~94 clips/s** on MPS
- Whisper-Tiny encoder forward @ 30 s, batch=32: ~17 clips/s on MPS (5.5× slower for ~3 AUC more quality)
- Full precompute (57 888 clips, 3 splits): 10 min on MPS
- `baseline_eval.py`: ~10 s
- `train_baseline_4.py`: ~2 s

---

## Open questions / next steps

1. **~~Does a smart-turn head help on DistilHuBERT?~~** *Answered: marginally.* `dh-v2` lands at 0.8855 disjoint AUC, +0.003 over B4 — within noise. The (B, 99, 768) sequence has *a little* more structure than the pooled (768,) vector, but not enough to close the gap to Whisper. Sister-experiment context: the same comparison on Whisper (v3 vs B4) went the *other* direction (smart-turn lost). For Whisper, mean-pool already saturated; for DistilHuBERT it almost does too.
2. **Can we close the 2.7 AUC gap to Whisper while keeping DistilHuBERT's latency?** Remaining options:
   - LoRA on the frozen DistilHuBERT encoder — small, targeted fine-tune that doesn't catastrophically forget the pretraining. ~50–200 K extra trainable params. This is the most principled untried experiment.
   - Try the full-size **HuBERT-base** (12 layers, ~94 M params) — likely closes the gap vs Whisper but kills the latency advantage. Worth one precompute to see where the ceiling actually sits for full-size HuBERT-family encoders.
   - **Temporal CNN head** like Whisper's v5. The Whisper sister experiment hit 0.9103 disjoint (tied with B4), implying the head architecture isn't the bottleneck for *Whisper*. The same head on DistilHuBERT might still help by ~0.5 AUC since DistilHuBERT's smart-turn head did edge out B4, but unlikely to close 2.7 AUC.
3. **Quantize the DistilHuBERT ONNX export.** Same recipe as smart-turn's INT8 calibration. Should give another 2–4× speedup, putting per-clip CPU latency in the 8–15 ms range.
4. **Stratified eval by augmentation tag** — done for `dh-v2` (per-aug AUCs 0.8846–0.8887, flat as predicted). Not yet recorded for the B1..B4 baselines; one-line addition to `baseline_eval.py` would do it.
5. **Cross-encoder picture.** Three data points so far:

   | Encoder | B4 disjoint AUC | Smart-turn head disjoint AUC | Temporal CNN head |
   |---|---|---|---|
   | Whisper-Tiny | 0.9097 | 0.9036 (v3) | 0.9103 (v5) — all tied within noise |
   | DistilHuBERT | 0.8827 | 0.8855 (dh-v2) | (not run) |
   | from-scratch 2D-CNN on raw mel | — | — | **0.9449 test AUC** |

   Pattern: a 2D-CNN trained from scratch on raw mel beats every frozen-encoder pipeline tested. Different encoders give different *ceilings*; head architecture barely moves the needle within an encoder. The encoder is the limiting factor, not the head.
