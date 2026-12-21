import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt

from audio_loader import load_audio
from dataset import load_metadata
from spectrogram import extract_stft


def extract_mel(audio, sr):

    magnitude = extract_stft(audio)

    power = magnitude ** 2

    mel_filters = librosa.filters.mel(
        sr=sr,
        n_fft=512,
        n_mels=64
    )

    mel = mel_filters @ power

    mel_db = librosa.power_to_db(
        mel,
        ref=np.max
    )

    return mel_db


if __name__ == "__main__":

    df = load_metadata()

    record = df[df["category"] == "dog"].iloc[0]

    audio, sr = load_audio(record["filename"])

    mel = extract_mel(audio, sr)

    print("Audio shape:", audio.shape)
    print("Mel spectrogram shape:", mel.shape)

    plt.figure(figsize=(12, 5))

    librosa.display.specshow(
        mel,
        sr=sr,
        hop_length=160,
        x_axis="time",
        y_axis="mel"
    )

    plt.colorbar(format="%+2.0f dB")
    plt.title("Dog Bark Mel Spectrogram")
    plt.tight_layout()
    plt.show()