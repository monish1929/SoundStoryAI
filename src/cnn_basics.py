import torch
import torch.nn as nn

from audio_loader import load_audio
from mel_spectrogram import extract_mel

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

audio, sr = load_audio("1-100032-A-0.wav")

mel = extract_mel(audio, sr)

X = torch.from_numpy(mel).float()

X = X.unsqueeze(0).unsqueeze(0)

X = X.to(device)

conv = nn.Conv2d(  #conv2d is the important function for convolutional neural netwok 
    in_channels=1,
    out_channels=16,
    kernel_size=3,
    stride=1,
    padding=1
).to(device)

output = conv(X)

print("Input shape:", X.shape)
print("Output shape:", output.shape)
print("Filter shape:", conv.weight.shape)

print("Total parameters:",
      sum(p.numel() for p in conv.parameters()))