from pathlib import Path

import numpy as np

from dataset import load_metadata
from audio_loader import load_audio
from mel_spectrogram import extract_mel


def build_cnn_dataset():

    df = load_metadata()

    X = []
    y = []
    folds = []

    for index, row in enumerate(df.itertuples()):

        audio, sr = load_audio(row.filename)

        mel = extract_mel(audio, sr)

        mel = np.asarray(mel, dtype=np.float32)

        if mel.shape != (64, 501):
            raise ValueError(
                f"Unexpected shape: {row.filename}, {mel.shape}"
            )

        # Add the channel dimension
        mel = np.expand_dims(mel, axis=0)

        X.append(mel)
        y.append(row.target)
        folds.append(row.fold)

        if (index + 1) % 100 == 0:
            print(f"Processed {index + 1}/{len(df)}")

    X = np.stack(X)
    y = np.array(y, dtype=np.int64)
    folds = np.array(folds, dtype=np.int64)

    print("X shape:", X.shape)
    print("y shape:", y.shape)
    print("Folds shape:", folds.shape)

    output_dir = (
        Path(__file__).resolve().parents[1]
        / "data" / "processed"
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    np.savez(
        output_dir / "cnn_dataset.npz",
        X=X,
        y=y,
        folds=folds
    )

    print("CNN dataset saved successfully!")


if __name__ == "__main__":
    build_cnn_dataset()