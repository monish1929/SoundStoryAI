from pathlib import Path
import pandas as pd

DATASET_ROOT = (
    Path(__file__).resolve().parent.parent
    / "data" / "raw" / "ESC-50"
)

AUDIO_DIR = DATASET_ROOT / "audio"
METADATA_PATH = DATASET_ROOT / "meta" / "esc50.csv"


def load_metadata():
    return pd.read_csv(METADATA_PATH)


def explore_dataset(df):

    print("Dataset shape:", df.shape)

    print("\nFirst 5 records:")
    print(df.head())

    print("\nTotal recordings:", len(df))

    print("Total classes:", df["category"].nunique())

    print("\nClass distribution:")
    print(df["category"].value_counts())

    print("\nFold distribution:")
    print(df["fold"].value_counts().sort_index())

    print("\nMissing values:")
    print(df.isnull().sum())


if __name__ == "__main__":

    df = load_metadata()

    explore_dataset(df)