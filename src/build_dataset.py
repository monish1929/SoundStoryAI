from pathlib import Path
import numpy as np

from dataset import load_metadata
from preprocessing import preprocess_audio


OUTPUT_DIR = (
    Path(__file__).resolve().parent.parent
    / "data" / "processed"
)


def build_dataset():

    df = load_metadata()

    X = []
    y = []
    folds = []

    total = len(df)

    for i, record in enumerate(
        df.itertuples(index=False)
    ):

        features = preprocess_audio(record.filename)

        X.append(features)
        y.append(record.target)
        folds.append(record.fold)

        if (i + 1) % 100 == 0:
            print(f"Processed {i + 1}/{total}")

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int64)
    folds = np.array(folds, dtype=np.int64)

    return X, y, folds


if __name__ == "__main__":

    X, y, folds = build_dataset()

    print("X shape:", X.shape)
    print("y shape:", y.shape)
    print("Folds shape:", folds.shape)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        OUTPUT_DIR / "mfcc_dataset.npz",
        X=X,
        y=y,
        folds=folds
    )

    print("Dataset saved successfully!")