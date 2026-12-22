from pathlib import Path

import numpy as np
import torch

from torch.utils.data import TensorDataset, DataLoader


def create_dataloaders(batch_size=32):

    path = (
        Path(__file__).resolve().parents[1]
        / "data" / "processed" / "cnn_dataset.npz"
    )

    with np.load(path) as data:
        X = data["X"]
        y = data["y"]
        folds = data["folds"]

    # Preserve our previous dataset split
    train_mask = folds <= 3
    val_mask = folds == 4

    X_train = X[train_mask]
    y_train = y[train_mask]

    X_val = X[val_mask]
    y_val = y[val_mask]

    # Standardization using training statistics only
    mean = float(X_train.mean())
    std = float(X_train.std())

    X_train = (X_train - mean) / (std + 1e-8)
    X_val = (X_val - mean) / (std + 1e-8)

    train_dataset = TensorDataset(
        torch.from_numpy(X_train).float(),
        torch.from_numpy(y_train).long()
    )

    val_dataset = TensorDataset(
        torch.from_numpy(X_val).float(),
        torch.from_numpy(y_val).long()
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    return train_loader, val_loader, mean, std


if __name__ == "__main__":

    train_loader, val_loader, mean, std = create_dataloaders()

    X, y = next(iter(train_loader))

    print("Training recordings:", len(train_loader.dataset))
    print("Validation recordings:", len(val_loader.dataset))

    print("Training batches:", len(train_loader))
    print("Validation batches:", len(val_loader))

    print("Batch features:", X.shape)
    print("Batch labels:", y.shape)