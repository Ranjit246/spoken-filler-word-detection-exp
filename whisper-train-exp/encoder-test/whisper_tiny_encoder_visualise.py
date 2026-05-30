import sys
import numpy as np
import torch
import whisper
import matplotlib.pyplot as plt


def encode(audio_path: str, device: str | None = None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = whisper.load_model("tiny", device=device)

    raw_audio = whisper.load_audio(audio_path)          # (N_samples,) at 16 kHz
    audio = whisper.pad_or_trim(raw_audio)              # padded to 30 s = 480 000 samples
    mel = whisper.log_mel_spectrogram(audio).to(device) # (80, 3000)  -- encoder input

    with torch.no_grad():
        features = model.encoder(mel.unsqueeze(0))      # (1, 1500, 384) -- encoder output

    return raw_audio, mel.cpu().numpy(), features.squeeze(0).cpu().numpy()


audio_path = "PTT-20260513-WA0003.wav"
raw_audio, mel, features = encode(audio_path)
print(f"audio:    {raw_audio.shape}  ({raw_audio.shape[0]/16000:.2f}s real)")
print(f"mel:      {mel.shape}        (80 bins x 3000 frames @ 100Hz / 10ms hop)")
print(f"features: {features.shape}   (1500 frames @ 50Hz / 20ms hop, 384 dim)")
np.save("encoder_features.npy", features)

# ---- per-frame stats: see what changed input -> output ----
real_seconds = raw_audio.shape[0] / 16000.0

mel_energy = mel.mean(axis=0)                                       # (3000,)  proxy: avg log-mel
feat_norm = np.linalg.norm(features, axis=1)                        # (1500,)  L2 of each frame
feat_delta = np.linalg.norm(np.diff(features, axis=0), axis=1)      # (1499,)  consecutive-frame change

t_mel = np.arange(mel.shape[1]) * 0.010                              # 10 ms hop
t_feat = np.arange(features.shape[0]) * 0.020                        # 20 ms hop
t_wave = np.arange(raw_audio.shape[0]) / 16000.0

# ---- candidate filler regions: low-delta plateaus inside speech ----
real_frames = int(real_seconds / 0.020)                              # ignore pad region

# voiced-frame mask from mel energy (resampled to 50 Hz to match features)
mel_at_feat = mel_energy[:real_frames * 2].reshape(-1, 2).mean(axis=1)  # 100Hz -> 50Hz
voiced_thresh = np.percentile(mel_at_feat, 60)                       # top 40% energy = voiced-ish
voiced = mel_at_feat > voiced_thresh                                 # (real_frames,)

delta_in_speech = feat_delta[: real_frames - 1][voiced[1:real_frames]]
low_thresh = np.percentile(delta_in_speech, 30) if delta_in_speech.size else 0
is_low = (feat_delta < low_thresh)
is_low[real_frames - 1:] = False                                     # mask pad
is_low[: real_frames - 1] &= voiced[1:real_frames]                   # only inside voiced

MIN_FRAMES = 8                                                       # 8 * 20ms = 160 ms
plateaus = []
i = 0
while i < len(is_low):
    if is_low[i]:
        j = i
        while j < len(is_low) and is_low[j]:
            j += 1
        if j - i >= MIN_FRAMES:
            plateaus.append((i * 0.020, j * 0.020))
        i = j
    else:
        i += 1
print(f"candidate filler plateaus (>={MIN_FRAMES*20}ms low-delta in voiced speech): {len(plateaus)}")
for s, e in plateaus:
    print(f"  {s:6.2f}s - {e:6.2f}s   ({(e-s)*1000:.0f} ms)")

# ---- plot ----
fig, axes = plt.subplots(5, 1, figsize=(12, 11), sharex=True)

axes[0].plot(t_wave, raw_audio, lw=0.3)
axes[0].axvline(real_seconds, color="r", ls="--", lw=0.8, label=f"real audio ends @ {real_seconds:.2f}s")
axes[0].set_ylabel("waveform")
axes[0].legend(loc="upper right", fontsize=8)

axes[1].imshow(mel, aspect="auto", origin="lower",
               extent=[t_mel[0], t_mel[-1], 0, mel.shape[0]])
axes[1].set_ylabel("mel bin\n(input, 80x3000)")

axes[2].imshow(features.T, aspect="auto", origin="lower",
               extent=[t_feat[0], t_feat[-1], 0, features.shape[1]])
axes[2].set_ylabel("encoder dim\n(output, 1500x384)")

axes[3].plot(t_mel, mel_energy, color="tab:blue", lw=0.8, label="mel mean (input)")
axes[3].plot(t_feat, feat_norm / feat_norm.max() * mel_energy.max(),
             color="tab:orange", lw=0.8, label="feature L2 norm (output, scaled)")
axes[3].axvline(real_seconds, color="r", ls="--", lw=0.8)
axes[3].set_ylabel("per-frame energy")
axes[3].legend(loc="upper right", fontsize=8)

axes[4].plot(t_feat[1:], feat_delta, color="tab:green", lw=0.8)
axes[4].axvline(real_seconds, color="r", ls="--", lw=0.8)
axes[4].set_ylabel("||feat[t]-feat[t-1]||\n(transitions)")
axes[4].set_xlabel("time (s)")

for ax in axes:
    for s, e in plateaus:
        ax.axvspan(s, e, color="orange", alpha=0.25, zorder=0)

plt.suptitle("Whisper-tiny encoder: input (mel) vs output (features)  —  orange = filler candidates", y=0.995)
plt.tight_layout()
plt.savefig("encoder_view.png", dpi=140)
print("saved -> encoder_view.png")

# 1500 = time frames
# 2 stride-2 on a 100 Hz Mel --> output: 50 Hz (one frame every 20 ms)

# 100 Hz = 100 samples per second = 1 frame/sample per 10 ms
# 16khz = 16000 samples / 1000 ms = 100 Mel frames / Second (160 hop length = window - overlap)
# 30 sec = 30 x 100 = 3000 -->> strid-2 conv --> 1500 
# 384 dim - fingerprint

# 1500 dim - for a 30 sec audio --> 50 dim for each second (Mel Feature)
# for each 50 hz -> 384 dim vector output (50 hz ~ 20 ms = frame)