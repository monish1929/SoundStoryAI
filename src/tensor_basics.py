import torch

from audio_loader import load_audio
from mel_spectrogram import extract_mel

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

audio, sr = load_audio("1-100032-A-0.wav")

mel = extract_mel(audio, sr)

tensor = torch.from_numpy(mel).float()

print("Original shape:", tensor.shape)

tensor = tensor.unsqueeze(0).unsqueeze(0)

tensor = tensor.to(device)

print("CNN input shape:", tensor.shape)
print("Data type:", tensor.dtype)
print("Device:", tensor.device)