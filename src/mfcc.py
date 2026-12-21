import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt

from scipy.fft import dct

from audio_loader import load_audio
from dataset import load_metadata
from mel_spectrogram import extract_mel


def extract_mfcc(audio, sr, n_mfcc=13):

    mel_db = extract_mel(audio, sr)

    coefficients = dct(
        mel_db,
        type=2,
        axis=0,
        norm="ortho"
    )

    mfcc = coefficients[:n_mfcc, :]

    return mfcc

def extract_mfcc_features(audio, sr):

    mfcc = extract_mfcc(audio, sr)

    mean = np.mean(mfcc, axis=1)

    std = np.std(mfcc, axis=1)

    features = np.concatenate([mean, std])

    return features

if __name__ == "__main__":

    df = load_metadata()

    record = df[df["category"] == "dog"].iloc[0]

    audio, sr = load_audio(record["filename"])

    mfcc = extract_mfcc(audio, sr)

    print("Audio shape:", audio.shape)
    print("MFCC shape:", mfcc.shape)

    plt.figure(figsize=(12, 5))

    librosa.display.specshow(
        mfcc,
        sr=sr,
        hop_length=160,
        x_axis="time"
    )

    plt.ylabel("MFCC coefficient")
    plt.colorbar()
    plt.title("Dog Bark MFCC")
    plt.tight_layout()
    plt.show()