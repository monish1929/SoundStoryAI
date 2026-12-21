import numpy as np
from audio_loader import load_audio
from mfcc import extract_mfcc_features
SAMPLE_RATE = 16000
DURATION = 5
TARGET_LENGTH = SAMPLE_RATE * DURATION


def fix_audio_length(audio):

    if len(audio) < TARGET_LENGTH:

        padding = TARGET_LENGTH - len(audio)

        audio = np.pad(audio, (0, padding))

    elif len(audio) > TARGET_LENGTH:

        audio = audio[:TARGET_LENGTH]

    return audio

def preprocess_audio(filename):

    audio, sr = load_audio(
        filename,
        sample_rate=SAMPLE_RATE
    )

    audio = fix_audio_length(audio)

    features = extract_mfcc_features(audio, sr)

    return features

if __name__ == "__main__":

    from dataset import load_metadata

    df = load_metadata()

    record = df.iloc[0]

    features = preprocess_audio(record["filename"])

    print("Filename:", record["filename"])
    print("Category:", record["category"])
    print("Target:", record["target"])
    print("Feature shape:", features.shape)
    print("Features:", features)