# Whisper-Tiny Filler Detection Experiments

Binary classification of short audio clips as **filler** ("uh", "um", "hmm", etc.) or **non-filler** using a frozen Whisper-Tiny encoder plus a lightweight learned head. Designed as a fast acoustic gate to place upstream of an end-of-turn detector (e.g. smart-turn) in a real-time voice-agent pipeline.

The experimental ladder we walked:

1. Verify the train/val/test splits have no augmentation leakage.
2. Precompute frozen-encoder features and train a logistic-regression / MLP **baseline** on pooled vectors.
3. Port smart-turn's architecture (Whisper-Tiny + attention-pool + MLP head) and try to beat the baseline by:
   - **v1**: head + last-two-encoder-blocks fine-tuned (2-phase training)
   - **v2**: head only, encoder fully frozen (smart-turn-faithful recipe)
4. Diagnose why v1/v2 *underperformed* the baseline (~1.5 AUC) and re-test with **no positional-embedding slice** (head-only on full 30s encoder context).
5. Export the trained model to ONNX (single-input, smart-turn-style contract).
6. Try to rescue the v2 sliced architecture with two principled fixes — **v4**: encoder-level key-padding mask + energy-aware valid-frame mask.
7. Test whether a **temporal CNN head** on cached frozen features breaks past the ~0.91 disjoint-AUC ceiling that B4 and v3 both hit — **v5**.

**Final headline: the simplest model wins, and there's a hard ~0.91 ceiling on frozen-Whisper-Tiny features.** A frozen-encoder masked-mean-pooled MLP (B4) scores **0.9097 disjoint AUC**. The smart-turn-style head with a sliced 2s positional embedding (v2) scores 0.8920 — **but** the same head fed full 30s encoder context (v3) recovers to 0.9036, confirming that the positional-embedding slice was the load-bearing issue. v4 *tried* to rescue the sliced architecture with principled fixes and **regressed** to 0.8665 — a +2 AUC penalty vs v2, refuting the "padding contamination" hypothesis. **v5 puts a 1D temporal CNN head on top of the same frozen features B4 uses; it lands at 0.9103 disjoint AUC — a tie with B4 within noise.** That tie is the experimental confirmation that ~0.91 is the *real ceiling* on frozen-Whisper-Tiny-feature approaches, regardless of head architecture. A from-scratch 2D-CNN on raw mel ([`../../cnn/model-test.ipynb`](../../cnn/model-test.ipynb)) hits **0.9449 test AUC** — ~4.5 AUC above any frozen-encoder pipeline here, because it sees frequency × time structure that Whisper's pre-pooled per-frame features have already collapsed. **Ship B4** if you want simple/small; **ship the 2D-CNN** if you want quality.

---

## Dataset

```
dataset/
├── train.csv        40 520 rows  (balanced: 20 260 filler / 20 260 non-filler)
├── val.csv           8 684 rows  (balanced: 4 344 / 4 340)
├── test.csv          8 684 rows  (balanced: 4 344 / 4 340)
├── filler/           ~28 946 WAV files       label = 1
└── non_filler/       ~28 946 WAV files       label = 0
```

**File naming**:
```
<uuid>_<session_timestamp>_<offset_within_session>_<aug_tag>.wav
e.g. cbddb711-71d8-471b-98d9-fd6953f8ad91_1776688806_005212_aug1_noise.wav
```

`aug_tag` is one of `orig`, `aug1_noise`, `aug2_slow`, `aug3_fast` — every source segment ships in 4 versions.

**CSV path quirk**: paths in the CSVs use directory prefixes `filler_mel/` and `non_filler_mel/`, but the actual files live in `filler/` and `non_filler/`. All scripts handle this with a `csv_to_disk_path()` helper that strips `_mel`.

**Audio properties**: 16 kHz mono PCM 16-bit. Duration is short and tight:

| Split | p50 | p90 | p99 | max |
|---|---|---|---|---|
| train | 0.293 s | 0.642 s | 0.985 s | 1.111 s |
| val   | 0.294 s | 0.640 s | 0.983 s | 1.111 s |
| test  | 0.299 s | 0.662 s | 0.987 s | 1.110 s |

This sub-second duration drives several decisions below: padding dilution becomes a real concern when the encoder sees a 30s window but the signal occupies only the first ~2-5% of it.

---

## Repository layout

This README lives inside `train-exp/`. Everything below is a path relative to here. `smart-turn/` sits outside `train-exp/` (one level up) and is referenced as `../smart-turn/`.

```
train-exp/                                  (this directory)
├── README.md                               (this file)
├── onnx_convert.md                         ONNX export notes (from Step 4)
├── dataset/                                raw data + CSV splits
│   ├── train.csv  val.csv  test.csv
│   ├── filler/                             ~28 946 WAVs   label = 1
│   └── non_filler/                         ~28 946 WAVs   label = 0
├── baseline/                               Steps 1 & 2 — split audit + baseline trainer
│   ├── verify_splits.py                    Step 1 — UUID-leakage audit
│   ├── precompute_features.py              Step 2a — frozen encoder + pooled vectors
│   ├── baseline_eval.py                    Step 2b — LR / MLP baselines (B1..B4)
│   ├── baseline_eval.log
│   ├── baseline_results.json               val / test / disjoint metrics for B1..B4
│   └── features/                           pooled vectors used by the baseline
│       ├── train.npz                       (40520, 384) mean_full + mean_masked + meta
│       ├── val.npz
│       └── test.npz
├── baseline-4-run/                         B4 packaged as a runnable train + predict CLI
│   ├── README.md
│   ├── train_baseline_4.py                 retrain B4 from cached features, persist artifacts
│   ├── predict.py                          single-function predict(wav_path)
│   └── model/                              StandardScaler + MLP weights + config
├── encoder-test/                           one-clip encoder inspection / visualization
│   ├── whisper_tiny_encoder.py             original feature-extraction reference
│   └── whisper_tiny_encoder_visualise.py
├── train.py                                Step 3 — smart-turn-style fine-tuning (v1, v2)
├── export_onnx.py                          Step 4 — ONNX export (FP32, dynamic batch)
├── precompute_full_window.py               Step 5a — full-window encoder features
├── train_head_only.py                      Step 5b — smart-turn head on cached features
├── temporal-head/                          Step 7 — 1D temporal CNN head (v5)
│   ├── README.md
│   ├── train_temporal_head.py
│   ├── precompute_2s_window.py             (built but unused; v5 used the existing features_full)
│   └── runs/v5_temporal_30s/               head state_dict + summary.json
├── features_full/                          (N, 60, 384) full-window features per clip
│   └── ...                                 [populated by precompute_full_window.py]
└── runs/
    ├── v1/                                 phase-1 head + phase-2 unfrozen
    ├── v2_headonly/                        head only, 5 epochs
    └── head_only_<timestamp>/              full-window head-only run

../smart-turn/                              upstream smart-turn project (architecture inspiration)
├── train.py                                SmartTurnV3Model definition (lines 63-133)
├── inference.py                            single-input ONNX inference reference
└── audio_utils.py                          truncate-to-last-N-seconds helper
```

---

## Quick start

All commands assume the project venv:

```bash
PY=/Users/ranjit/Home/filler-research/venv/bin/python
cd /Users/ranjit/Home/filler-research/whisper-tiny-exp/train-exp
```

```bash
# 1. Split sanity check
$PY baseline/verify_splits.py

# 2. Baseline (frozen encoder + LR / MLP)
$PY baseline/precompute_features.py --splits val test train   # ~50 min on MPS
$PY baseline/baseline_eval.py                                 # ~10 s; writes baseline/baseline_results.json

# 2b. B4 as a runnable predictor
$PY baseline-4-run/train_baseline_4.py                        # ~4 s; writes baseline-4-run/model/
$PY baseline-4-run/predict.py path/to/clip.wav                # one-shot prediction

# 3. Smart-turn-style fine-tuning
$PY train.py --run-name v1                                    # phase 1 + phase 2 (~10 min)
$PY train.py --run-name v2_headonly --phase1-epochs 5 --phase2-epochs 0   # ~3 min

# 4. ONNX export (single-input, smart-turn-style)
$PY export_onnx.py --checkpoint runs/v2_headonly/model.pt
#   --with-masking  to add a `valid_frames` input that preserves attention masking

# 5. Full-window head-only
$PY precompute_full_window.py --splits val test train         # ~50 min
$PY train_head_only.py --run-name head_full_window            # ~2 min

# 6. v4 -- principled fixes on the sliced architecture (a negative result, see below)
$PY train_v4.py --run-name v4_masked_energy --epochs 5         # ~3 min

# 7. v5 -- 1D temporal CNN head on cached v3 features
$PY temporal-head/train_temporal_head.py --run-name v5_temporal_30s   # ~30 s on cached features
```

---

## Results

All numbers below are AUC. The **UUID-disjoint test slice** is the honest out-of-speaker number — the 2 144 test rows whose call-UUID does not appear in `train.csv`.

### Headline table

| # | Approach | Pool | Encoder | Head trainable | val AUC | test AUC | **uuid-disjoint AUC** |
|---|---|---|---|---|---|---|---|
| B1 | Logistic regression on frozen features | mean over **all 1500** frames (full) | 30s native, frozen | — (sklearn LR) | 0.8551 | 0.8634 | 0.8627 |
| B2 | 2-layer MLP on frozen features         | mean over **all 1500** frames (full) | 30s native, frozen | 49K | 0.8760 | 0.8777 | 0.8882 |
| B3 | Logistic regression on frozen features | mean over **valid frames only**     | 30s native, frozen | — | 0.8811 | 0.8795 | 0.8871 |
| **B4** | **2-layer MLP on frozen features** | **mean over valid frames only** | **30s native, frozen** | **49K** | **0.9014** | **0.8976** | **0.9097** |
| v1 | Smart-turn head (att-pool + 3-layer MLP), 2-phase fine-tune | learned att-pool over 100 frames (masked) | 2s sliced, last 2 blocks unfrozen | 3.8M | 0.8889 | 0.8813 | 0.8941 |
| v2 | Smart-turn head, head only (encoder frozen throughout) | learned att-pool over 100 frames (masked) | 2s sliced, frozen | 214K | 0.8888 | 0.8811 | 0.8920 |
| v3 | Smart-turn head on cached **full 30s context** features | learned att-pool over **60 frames** (masked) | 30s native, frozen | 214K | 0.8953 | 0.8946 | 0.9036 |
| v4 | Sliced architecture + encoder-level attention mask (A) + energy-aware valid mask (C) | learned att-pool over 100 frames (masked) | 2s sliced, frozen | 214K | 0.8652 | 0.8652 | 0.8665 |
| v5 | **1D temporal CNN head** on cached v3 features (3 Conv1d blocks + adaptive avg pool) | conv stack → adaptive avg pool over 60 frames | 30s native, frozen | 419K | 0.9000 | 0.8984 | 0.9103 |
| *ext* | 2D-CNN on raw mel (no Whisper encoder), trained from scratch | conv stack on (1, 64, 101) mel image | — (no encoder) | 3.3M | — | **0.9449** | — |

**The winner among frozen-Whisper pipelines is B4**, with **v5 tied within noise** (0.9097 vs 0.9103 disjoint AUC). The real winner overall is the **2D-CNN on raw mel** at 0.9449 test AUC, which is ~4.5 AUC above any frozen-encoder approach here. B4 is packaged as a runnable train + predict CLI under [`baseline-4-run/`](baseline-4-run/); the 2D-CNN lives in [`../../cnn/model-test.ipynb`](../../cnn/model-test.ipynb).

**What v3 proved:**
- v3 vs. v2: +1.2 AUC. Keeping `max_source_positions=1500` instead of slicing it to 100 was worth most of v2's deficit. The slicing was a real bug — **the smart-turn recipe is sensitive to it for short-clip datasets like ours.**
- v3 vs. B4: −0.6 AUC. Even with the encoder running at its native 30s context, the **learned attention pool + 3-layer MLP head doesn't beat masked-mean + 2-layer MLP** on this task. The attention pool can only attend to the same `valid_frames` the masked-mean averages over; with such short windows there isn't much spatial structure for attention to discover beyond "average everything that's real audio".

### Stratified test AUC by augmentation tag (v2)

| Aug | n | acc | f1 | AUC |
|---|---|---|---|---|
| orig       | 2171 | 0.8001 | 0.7957 | 0.8854 |
| aug1_noise | 2171 | 0.8006 | 0.8006 | 0.8797 |
| aug2_slow  | 2171 | 0.8019 | 0.8024 | 0.8794 |
| aug3_fast  | 2171 | 0.8001 | 0.7923 | 0.8814 |

Spread of <1 AUC across augmentations — the model is genuinely robust to noise / speed perturbations, not just memorizing one easy variant.

---

## Experiment timeline (in detail)

### 0. Initial proposal — proceed only after a baseline

When asked to build a smart-turn-style classifier directly, the recommendation was **not** to skip a baseline. Rationale:

1. **Sanity-checks the data.** A logistic regression on frozen features cannot benefit from architecture cleverness — if it scores 60% AUC there is a data problem (mislabels, leak) that no fine-tune will rescue.
2. **Establishes a floor.** The full pipeline only earns its complexity if it beats the linear baseline by a clear margin.
3. **Catches augmentation leakage cheaply.** If `_orig`, `_aug1_noise`, `_aug2_slow`, `_aug3_fast` of the same clip end up in different splits, simple models will already report inflated test numbers. The leakage is visible before any fine-tune.

Decision: do baseline before fine-tune.

### 1. Split-integrity audit — `baseline/verify_splits.py`

Parsed the UUID from every filename and reported per-split sizes plus cross-split UUID overlap.

| Split | rows | uuids | label balance |
|---|---|---|---|
| train | 40 520 | 5 113 | 50/50 |
| val   |  8 684 | 1 779 | 50/50 |
| test  |  8 684 | 1 753 | 50/50 |

**Cross-split UUID overlap: 2 164 UUIDs appear in more than one split.**

But the UUID is a *session/call* identifier, not a clip identifier — the same call's `_005212_` segment can be in train while its `_022645_` segment is in test. The 4 augmentations of any given segment do stay in one split (no aug leak). So the splits aren't catastrophically broken, but they do leave open the question of speaker memorization.

Decision: report two test numbers going forward — `test_full` (in-speaker) and `test_uuid_disjoint` (out-of-speaker). The latter is the honest deployment-relevant number.

### 2. Baseline — `baseline/precompute_features.py` + `baseline/baseline_eval.py`

Pipeline:

1. For every WAV: `whisper.load_audio` → `pad_or_trim` to 30 s → `log_mel_spectrogram` (80, 3000) → frozen `model.encoder` → (1500, 384).
2. Pool two ways per clip:
   - `mean_full` — mean over all 1500 encoder frames.
   - `mean_masked` — mean over only the first `max(1, ⌈duration_s × 50⌉)` frames (typically 5–60 frames out of 1500 for sub-second clips).
3. Train logistic regression and a small 2-layer MLP on the train split, select on val by AUC, evaluate on all three slices.

Runtime: ~50 min precompute on MPS at ~17 clips/s; baseline_eval itself takes ~10 s.

**What the four resulting numbers told us:**

- `mean_masked` beats `mean_full` by ~2 AUC. Padding-frame dilution is real but smaller than expected — silence frames contribute a near-constant bias rather than active noise. *Masking is the right thing to do but not the make-or-break factor.*
- MLP beats LR by ~2 AUC. *Features are mostly linearly separable; a nonlinear head adds modest value.*
- `test_full ≈ test_uuid_disjoint` (within 1 AUC). *Speaker memorization is not detectable at this scale. Existing splits are honest enough; can report `test_full` going forward.*
- All four numbers land in the 0.86–0.91 range. *Task is learnable, labels are clean, encoder features carry strong filler signal. No data pathology.*

Decision: use B4 (MLP on `mean_masked`) as the bar to beat for any subsequent architecture. B4 is packaged as a standalone train + predict CLI under `baseline-4-run/` (see its README for usage details).

### 3. Smart-turn-style fine-tune — `train.py` (v1 and v2)

Architecture ported from [`../smart-turn/train.py:63-133`](../smart-turn/train.py):

- Whisper-Tiny encoder, positional embedding sliced from `(1500, 384)` → `(100, 384)` (because dataset durations are <1.2 s, a 2 s window has plenty of margin).
- Learned attention pool: `Linear(384, 256) → Tanh → Linear(256, 1) → softmax`.
- Classifier: `Linear(384, 256) → LayerNorm → GELU → Dropout(0.1) → Linear(256, 64) → GELU → Linear(64, 1)`.
- `BCEWithLogitsLoss` with **per-batch dynamic `pos_weight`** (`(#neg / #pos).clamp(0.1, 10.0)`).
- **Masked attention pool**: positions ≥ `valid_frames` filled with `-inf` before softmax so padded frames receive zero attention weight. This is the largest *adaptation* vs. smart-turn proper — smart-turn's 8 s windows are mostly filled, so they never needed masking; our 2 s windows are ~85% silence-padded.

Preprocessing: HF `WhisperFeatureExtractor(chunk_length=2, do_normalize=True)` — matches smart-turn's preprocessing.

**v1 — two-phase fine-tune** (phase 1 head only at lr=1e-3, phase 2 last 2 encoder blocks unfrozen with head_lr=1e-4 + encoder_lr=1e-5):

- Phase 1 best val AUC: 0.8896 (epoch 3)
- Phase 2 best val AUC: 0.8889 (epoch 1) — phase 2 monotonically *degraded* val AUC each epoch while train loss kept dropping (overfit).
- Final test: val 0.8889 / test 0.8813 / **disjoint 0.8941** — **lost to baseline by 1.6 AUC.**

Three hypotheses for the loss:
1. **Positional-embedding slice.** Whisper-Tiny was pretrained on full `(1500, 384)` positions; replacing it with the first 100 rows is a surgical perturbation that may degrade the encoder's pretrained features more than the head can recover.
2. **Phase-2 LR / capacity.** Unfreezing 3.8M encoder params on 40k clips at lr=1e-5 over 3 epochs is too aggressive; classic overfit.
3. **Preprocessing drift.** Baseline used openai-whisper `log_mel_spectrogram`; train.py uses HF `WhisperFeatureExtractor(do_normalize=True)`. Different feature space, though both are valid Whisper inputs.

Decision: follow smart-turn more faithfully — encoder frozen throughout, longer head-only training. This is v2.

**v2 — head-only, 5 epochs, encoder frozen** (matches smart-turn's `Frozen: Whisper encoder frozen implicitly (only head trained)` setup):

- Best val AUC: 0.8888 — *plateaued by epoch 3*, extra epochs did not help.
- Final test: val 0.8888 / test 0.8811 / **disjoint 0.8920** — **also lost to baseline by 1.8 AUC**, essentially matching v1.

Conclusion: phase-2 fine-tuning wasn't the culprit. The smart-turn head with a 2 s sliced positional embedding underperforms the baseline by ~1.5 AUC regardless of how the encoder is trained. The remaining suspect is **the positional-embedding slice itself.**

### 4. ONNX export — `export_onnx.py`

Mirrors [`../smart-turn/train.py:194-263`](../smart-turn/train.py). The exported FP32 ONNX:

- Single input `input_features` of shape `(batch, 80, mel_frames)` (200 for the 2 s window).
- Output `probability` of shape `(batch, 1)` — sigmoid baked inside the wrapper, so callers get a probability directly (matches smart-turn's `predict_endpoint` contract).
- Dynamic batch via `torch.export.Dim.DYNAMIC`.
- `onnx.checker` passes; ORT-vs-PyTorch parity at batch=2 is `3.82e-8`.
- File size: 32 MB.

Caveat: the trained model uses **per-clip attention masking** but smart-turn's contract is single-input. The default export omits masking — at inference the attention pool can place weight on padded silence frames. Pass `--with-masking` for a two-input ONNX (`input_features` + `valid_frames`) that preserves training-time behaviour.

```bash
$PY export_onnx.py --checkpoint runs/v2_headonly/model.pt
# or:
$PY export_onnx.py --checkpoint runs/v2_headonly/model.pt --with-masking
```

### 5. Don't slice the positional embedding — `precompute_full_window.py` + `train_head_only.py` *(in flight)*

Hypothesis from §3: slicing the pretrained `embed_positions` from `(1500, 384)` → `(100, 384)` is the load-bearing source of the v1/v2 underperformance. The baseline (B4) implicitly tested the opposite design — full 30 s encoder context, pool first `valid_frames` outputs — and won by 1.5 AUC.

To test cleanly, run the smart-turn head **on the encoder's native 30 s output**, with no slicing.

**Why a two-stage pipeline (precompute + head-only train) instead of just `--window-s 30` on train.py?**

- The encoder is frozen anyway → running it inside the training loop is wasted compute.
- A full-window training epoch is 40 520 clips / 17 clips/s ≈ **40 min/epoch**; 3 epochs + eval ≈ **3.5 hours** total.
- Precompute the encoder once (~50 min), cache the first 60 frames per clip (covers the longest 1.11 s clip with margin) → head-only training is ~2 min for 20 epochs. **Net: ~55 min instead of 3.5 hours, same model.**

**Disk math.** Saving the first 60 frames in `float16`: 57 889 clips × 60 × 384 × 2 bytes ≈ **2.5 GB total**.

**Architecture for `train_head_only.py`**: the smart-turn `FillerHead` — `pool_attention(384→256→Tanh→1) + classifier(384→256→LN→GELU→Dropout(0.1)→64→GELU→1)`, masked attention pool over the first 60 frames, BCEWithLogitsLoss + dynamic `pos_weight`. AdamW lr=1e-3 + cosine warmup, early stop on val AUC with patience=5, max 20 epochs.

Expected outcomes:

- **If v3 beats B4** (>0.91 disjoint AUC): the smart-turn head was the right idea, the slice was the bug. Ship v3 (precompute + head-only) as the production path.
- **If v3 ties or loses to B4**: the smart-turn-style attention pool simply isn't a better fit than masked-mean for this task at this dataset size. Ship B4 (sklearn MLP on `mean_masked`) — it's smaller, faster, and the same quality.

Either result is conclusive.

**Actual outcome (v3 results):**

| Slice | v2 (sliced 100) | **v3 (full 1500)** | B4 (baseline) | v3 − v2 | v3 − B4 |
|---|---|---|---|---|---|
| val AUC          | 0.8888 | 0.8953 | 0.9014 | **+0.0065** | −0.0061 |
| test AUC         | 0.8811 | 0.8946 | 0.8976 | **+0.0135** | −0.0030 |
| disjoint AUC     | 0.8920 | 0.9036 | 0.9097 | **+0.0116** | −0.0061 |

Stratified test AUC by augmentation tag (v3): orig 0.8988 / aug1_noise 0.8928 / aug2_slow 0.8958 / aug3_fast 0.8940 — same flat profile as v2 (≤1 AUC spread).

Training ran in **~12 s** for 8 epochs (early-stopped at val patience=5) on cached features — vs. the 3.5 hr it would have taken to fine-tune end-to-end with `--window-s 30`. The caching architecture paid off cleanly.

**Two findings, both actionable:**

1. The positional-embedding slice was real and costly. If anyone re-uses smart-turn's recipe for sub-second clips, **do not slice** `max_source_positions` below ~400 even if the clip durations are tiny — the slicing degrades Whisper's pretrained representations more than the head can recover.
2. The smart-turn architecture is still the wrong tool for **this** task. The attention pool has no edge over masked-mean when there's only ~30 valid frames of essentially uniform content (a single filler/non-filler decision). Ship B4.

### 6. Rescue attempt on the sliced architecture — `train_v4.py` *(negative result)*

After v3 showed that not-slicing recovers most of the gap, the question remained: can the sliced 2 s architecture also be rescued? Two principled fixes were proposed and implemented together:

- **(A) Encoder-level key-padding mask.** HF's `WhisperEncoder` hard-codes `attention_mask=None` for every layer (modeling_whisper.py:49). At `max_source_positions=100` we suspected that padded-silence positions 15–99 were contaminating signal positions 0–15 through unmasked self-attention. v4 replicates the encoder forward and propagates a real `(B, 100)` boolean mask through every encoder layer's attention.
- **(C) Energy-aware valid mask.** Replaces `valid_frames = ⌈duration_s × 50⌉` with a per-clip relative threshold on raw waveform amplitude (5 % of peak, computed per 320-sample window). Used for *both* encoder attention and the head's pooling attention. Excludes leading / trailing silence inside the recorded clip.

Same architecture as v2 otherwise (2 s window, sliced PE @ 100, frozen encoder, smart-turn head, 5 head-only epochs, lr=1e-3, cosine warmup).

**Result: v4 regressed by ~2 AUC vs v2.**

| Slice | v2 | **v4** | Δ |
|---|---|---|---|
| val AUC          | 0.8888 | 0.8652 | **−0.0236** |
| test AUC         | 0.8811 | 0.8652 | −0.0159 |
| disjoint AUC     | 0.8920 | 0.8665 | **−0.0255** |

Per-aug AUCs flat (0.857–0.869); not an augmentation-specific failure. Train loss fell smoothly (0.61 → 0.27) and val AUC peaked at epoch 3 then plateaued — *not* a classic overfit, just a model converging to a worse optimum.

**What this refutes.** The "padding contamination in self-attention" hypothesis is wrong, or at least not the dominant factor. Adding a key-padding mask to frozen Whisper's encoder doesn't denoise its hidden states — it pushes them out-of-distribution. The pretrained attention weights were calibrated for softmax over ~1500 keys; forcing softmax over ~15 keys produces hidden states the head was not trained against and cannot decode as cleanly.

**Lesson.** For a *frozen* pretrained encoder, **don't modify the attention computation.** The encoder's whole job is the pretrained representation; intervening on its forward (mask, slice, prune) is a perturbation, not a fix. Either keep the encoder forward exactly as pretrained (B4, v3 — both work), or train *additional* parameters around it (LoRA / adapters) without touching the original computation.

**Where the runway still lives** (post-v4):

1. **LoRA on the frozen encoder, sliced 100.** Adds ~50–200 K rank-r adapter params into encoder QKV projections; the original attention pattern stays intact, the adapters nudge it. Cheap to try; likely cracks ≥0.92 AUC on the 2 s architecture if anything will.
2. **Multi-pool head on B4 features.** `concat(mean_masked, max_masked, std_masked, attention_pool) → MLP`. Doesn't touch the encoder at all. Different temporal moments capture different filler signatures.
3. **B4 + light augmentation** (SpecAugment / waveform noise / mixup). Standard regularization; small but free wins.
4. **Different encoder entirely** — `wav2vec2-base` or `HuBERT-base` (frozen). Both pretrained on short-utterance distributions and likely a better fit than Whisper for sub-second clips.

### 7. Temporal CNN head on frozen features — [`temporal-head/train_temporal_head.py`](temporal-head/train_temporal_head.py)

Motivated by a sharp datapoint from outside the frozen-encoder family: a from-scratch 2D-CNN on raw mel ([`../../cnn/model-test.ipynb`](../../cnn/model-test.ipynb), 3.3 M params, ~0.5 ms inference) hits **0.9449 test AUC** — ~4.5 AUC above any frozen-Whisper-encoder run here. The same dataset, the same splits. The CNN's only architectural advantage is that it keeps temporal structure through stacked conv + max-pool, while everything in the v* family pools the time axis to one vector before classifying. So: does adding a temporal CNN *on top of* frozen Whisper features close that gap?

Architecture (`TemporalCNNHead`):

```
input (B, T=60, D=384)            cached v3 features (30s encoder context, first 60 frames)
  -> mask positions >= valid_frames to 0
  -> transpose to (B, D=384, T=60)
  -> Conv1d(384, 256, k=3) + BN + GELU
  -> Conv1d(256, 128, k=3) + BN + GELU + MaxPool1d(2)    -> (B, 128, 30)
  -> Conv1d(128,  64, k=3) + BN + GELU + MaxPool1d(2)    -> (B, 64, 15)
  -> AdaptiveAvgPool1d(1) -> Dropout(0.3) -> Linear(64, 1)
```

419 K trainable params. AdamW lr=1e-3, cosine warmup, early-stop on val AUC patience=7.

**Result: 0.9000 val / 0.8984 test / 0.9103 disjoint AUC.** Training peaked at epoch 2; train loss kept dropping (0.37 → 0.08) while val AUC drifted down (0.9000 → 0.8721). Classic overfit — the conv stack has plenty of capacity but Whisper's features simply do not contain another ~3 AUC of temporal signal beyond what masked-mean already captures.

**What this proves (and what it rules out):**

| Comparison | Result | Interpretation |
|---|---|---|
| v5 (temporal CNN) vs v3 (attention pool head) | +0.7 AUC disjoint | Conv > learned attention pool on this data. Attention pool was a slightly suboptimal head. |
| v5 vs B4 (masked-mean + MLP) | tie within noise (0.9103 vs 0.9097) | **Masked-mean already extracts everything useful from Whisper's 60-frame outputs.** No further temporal structure remains for a conv stack to discover. |
| v5 vs 2D-CNN on raw mel | −4.7 AUC test | The 2D-CNN wins by seeing **frequency × time joint structure** that Whisper's encoder has already collapsed into 384-d per-frame vectors. Frozen-Whisper-feature approaches have a hard ceiling around 0.91 disjoint AUC, independent of head architecture. |

**Why Whisper-Tiny features cap at 0.91 here.** Whisper-Tiny's encoder has already mixed frequency × time through 4 self-attention layers before producing each 384-d frame. By the time we get `(60, 384)` cached features, **adjacent frames are heavily correlated** — there's no fresh temporal structure for a conv stack to find. The 2D-CNN doesn't have this problem: it sees raw mel (uncorrelated bins × time) and learns its own filters from scratch over the full freq×time joint structure. For *this* binary task at sub-second clips, that joint freq×time view turns out to be worth ~4 AUC.

**Updated runway** (post-v5):

1. **Just ship the 2D-CNN.** 0.9449 test AUC, 3.3 M params, 0.5 ms inference. None of the frozen-Whisper-feature approaches in this directory are catching it.
2. **LoRA on Whisper encoder.** If you want to *combine* pretrained features with task-specific adaptation, this is the most principled path. Could plausibly beat the 2D-CNN by letting the encoder learn task-specific frequency selectivity in addition to its pretrained representation.
3. **Different encoder entirely** — wav2vec2-base or HuBERT-base. Both are designed for short utterances; their frame-level features may not have collapsed the joint structure the way Whisper-Tiny's have.

Items 2 and 4 from the post-v4 list survive into the post-v5 list; items 1 and 3 (multi-pool head, B4 + augmentation) are unlikely to help past 0.91 given what v5 shows about the underlying feature ceiling.

---

## Decisions and their reasoning

| Decision | Reason |
|---|---|
| Build a baseline before any fine-tune. | Cheapest way to sanity-check the data and create a hard number for the bigger architecture to beat. Saved us from chasing accuracy gains that wouldn't exist. |
| Report `test_uuid_disjoint` alongside `test_full`. | The audit found 2 164 cross-split UUIDs. Two numbers detects speaker memorization; one number hides it. In practice the gap is <1 AUC, so memorization isn't a real concern — but we know that now. |
| Use the existing splits as-is instead of re-splitting by UUID. | The two test slices agree, so re-splitting would have been wasted work. If the gap had been >5 AUC we would have rebuilt the splits. |
| Mask attention to `valid_frames`. | Sub-second clips in a 2 s / 30 s window means 85–99% of encoder output frames are silence-derived. Masking on `mean_masked` gave +2 AUC over `mean_full` in the baseline; we expect the same on attention pool. |
| Use `soundfile.read` (not `whisper.load_audio`) inside the training Dataset. | 0.2 ms/file vs 50 ms/file — 300× faster I/O. With multi-worker DataLoader, audio I/O stops being a bottleneck. |
| Use HF `WhisperFeatureExtractor` (not openai-whisper) for trainable pipelines. | Smart-turn does. The two produce essentially the same log-mel; `do_normalize=True` adds a per-clip mean/std step that the encoder is trained to handle. The encoder doesn't care about absolute statistics as long as train/eval are consistent. |
| Use `do_normalize=True` even though the baseline didn't. | Smart-turn does; the encoder was pretrained with this preprocessing convention; consistency between train/eval inside one run matters more than apples-to-apples with the baseline. The baseline → fine-tune comparison is loose ±0.5 AUC because of this. |
| `max_source_positions = 100` (2 s window) for v1/v2. | p99 clip duration is 0.99 s; 2 s gives margin without paying for Whisper's default 30 s context. Matches smart-turn's approach of shrinking to fit the task. |
| Two-phase fine-tune in v1 (head, then unfreeze last 2 blocks). | Standard recipe for adapting a frozen pretrained encoder to a downstream head — phase 1 warms up the head from random init, phase 2 lets the encoder bend slightly to fit. Didn't help here, but established a clean baseline for v2. |
| Drop phase 2 in v2. | v1's phase 2 *degraded* val AUC every epoch — encoder fine-tuning was harming, not helping. Removing it matches smart-turn's published recipe exactly. |
| Default ONNX is single-input (no masking). | Matches smart-turn's deployment contract: load WAV → mel → predict. Provided `--with-masking` for the (better) two-input variant if the caller can compute `valid_frames`. |
| Cache full-window features once instead of training end-to-end with the 30 s window. | Encoder is frozen → caching is mathematically equivalent and ~4× faster end-to-end. Iteration on the head becomes minutes instead of hours. |
| Move baseline scripts + cached features into `baseline/`. | The baseline is a self-contained sub-experiment with its own inputs (`features/`) and outputs (`baseline_results.json`). Keeping it together makes the layout legible. `baseline-4-run/` is the deployment packaging of B4. |
| **Don't modify a frozen pretrained encoder's forward (v4 lesson).** | v4 added a key-padding mask to encoder self-attention and regressed by 2 AUC vs v2. The pretrained attention weights were calibrated over the full token set; truncating the attention domain pushes hidden states out-of-distribution. For frozen encoders, only modify inputs and downstream head — never the encoder's compute. To adapt the encoder, add LoRA / adapters *around* the frozen weights instead. |
| **Once two structurally different heads converge to the same ceiling, the encoder is the limit (v5 lesson).** | B4 (masked-mean + MLP, 49 K params) and v5 (1D temporal CNN, 419 K params) both land at 0.91 disjoint AUC. That's not a coincidence — Whisper-Tiny's encoder has already mixed frequency × time, so heads downstream see correlated features with limited extra structure to extract. To break this ceiling, swap the encoder (LoRA, different backbone, or end-to-end fine-tune) — not the head. |

---

## Hardware / environment

- macOS Darwin 25.2.0, Python 3.12, venv at `/Users/ranjit/Home/filler-research/venv`
- PyTorch 2.12 with MPS backend; encoder forward at ~17 clips/s @ 30s window (batch 32) and ~1270 clips/s @ 2s window (batch 64).
- HF transformers 5.8.1, openai-whisper 20250625, soundfile 0.13.1
- ONNX 1.21.0, onnxruntime 1.26.0
- sklearn 1.8.0 for baseline classifiers and metrics

---

## Open questions

- **~~Does v3 beat the baseline?~~** *Answered: no.* v3 (0.9036 disjoint AUC) lost to B4 (0.9097) by 0.6 AUC despite closing 75% of v2's gap. The slicing was the bug; the smart-turn attention pool is genuinely no better than masked-mean on this task. **Decision: ship B4.**
- **Latency at inference.** B4 inference (`baseline-4-run/predict.py`) runs at ~88 ms / clip on CPU including audio I/O, dominated by the Whisper-Tiny encoder forward at 30 s mel input. ~50 ms / clip on MPS. Acceptable for per-utterance or near-real-time gates; tight for sub-100ms streaming loops.
- **Quantization** of the encoder. Smart-turn's static INT8 calibration ([`../smart-turn/train.py:266-313`](../smart-turn/train.py)) is portable to a frozen-encoder-only ONNX wrapper — typically 2–4× faster than FP32 with negligible quality loss. Worth doing if CPU latency becomes a constraint.
- **Layer pruning.** v1's phase 2 result showed unfreezing the last 2 Whisper-Tiny encoder layers didn't help. They may not be contributing — dropping them would roughly halve encoder forward cost for a likely free quality match. Cheapest latency win if pursued.
- **~~Does a temporal CNN head close the 4-AUC gap to the 2D-CNN?~~** *Answered: no.* v5 lands at 0.9103 disjoint AUC — tied with B4, ~3.5 AUC behind the 2D-CNN. Frozen Whisper-Tiny features have a hard ~0.91 ceiling because the encoder has already collapsed joint freq×time structure. Pushing past requires changing the encoder, not the head.
- **Is the ~0.91 ceiling Whisper-specific, or universal for short-clip frozen-encoder approaches?** Sister experiment with DistilHuBERT ([`../distilhubert-train-exp/`](../distilhubert-train-exp/)) tested this — DistilHuBERT's B4 lands at 0.8827, below Whisper's 0.9097. The ceiling is encoder-dependent. wav2vec2-base / HuBERT-base (full size, not the distilled student) are the obvious next backbones to test.
