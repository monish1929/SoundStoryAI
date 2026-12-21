import librosa
import numpy as np
import matplotlib.pyplot as plt

from dataset import AUDIO_DIR, load_metadata


def load_audio(filename, sample_rate=16000):

    path = AUDIO_DIR / filename

    audio, sr = librosa.load(
        path,
        sr=sample_rate,
        mono=True
    )

    return audio, sr


if __name__ == "__main__":

    df = load_metadata()

    record = df[df["category"] == "dog"].iloc[0]

    audio, sr = load_audio(record["filename"])

    print("Filename:", record["filename"])
    print("Category:", record["category"])
    print("Sample rate:", sr)
    print("Audio shape:", audio.shape)
    print("Data type:", audio.dtype)
    print("Duration:", len(audio) / sr)
    print("Maximum amplitude:", np.max(audio))
    print("Minimum amplitude:", np.min(audio))

    time = np.arange(len(audio)) / sr

    plt.figure(figsize=(12, 4))
    plt.plot(time, audio)
    plt.title(record["category"])
    plt.xlabel("Time (seconds)")
    plt.ylabel("Amplitude")
    plt.grid()
    plt.show()