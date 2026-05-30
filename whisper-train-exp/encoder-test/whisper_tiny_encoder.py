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