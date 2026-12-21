import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt

from audio_loader import load_audio
from dataset import load_metadata


def extract_stft(audio):

    stft = librosa.stft(
        audio,
        n_fft=512,
        hop_length=160,
        win_length=400,
        window="hann"
    )

    magnitude = np.abs(stft)

    return magnitude


if __name__ == "__main__":

    df = load_metadata()

    record = df[df["category"] == "dog"].iloc[0]

    audio, sr = load_audio(record["filename"])

    magnitude = extract_stft(audio)

    print("Audio shape:", audio.shape)
    print("STFT shape:", magnitude.shape)

    db = librosa.amplitude_to_db(
        magnitude,
        ref=np.max
    )

    plt.figure(figsize=(12, 5))

    librosa.display.specshow(
        db,
        sr=sr,
        hop_length=160,
        x_axis="time",
        y_axis="linear"
    )

    plt.colorbar(format="%+2.0f dB")
    plt.title("Dog Bark Spectrogram")
    plt.tight_layout()
    plt.show()