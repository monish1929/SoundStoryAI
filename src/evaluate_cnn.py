import numpy as np
import torch

from pathlib import Path
from time import perf_counter

from torch.utils.data import TensorDataset, DataLoader

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from cnn_model_v2 import SoundStoryCNNV2

ROOT = Path(__file__).resolve().parents[1]

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

def load_model():

    checkpoint = torch.load(
        ROOT / "checkpoints" / "cnn_model_v2.pth",
        map_location=device,
        weights_only=True
    )

    model = SoundStoryCNNV2().to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    return model, checkpoint

def load_test_data(checkpoint):

    with np.load(
        ROOT / "data" / "processed" / "cnn_dataset.npz"
    ) as data:

        mask = data["folds"] == 5

        X_test = data["X"][mask]
        y_test = data["y"][mask]

    mean = checkpoint["mean"]
    std = checkpoint["std"]

    X_test = (X_test - mean) / (std + 1e-8)

    dataset = TensorDataset(
        torch.from_numpy(X_test).float(),
        torch.from_numpy(y_test).long()
    )

    return DataLoader(
        dataset,
        batch_size=32,
        shuffle=False
    )

def evaluate(model, loader):

    actual = []
    predicted = []

    total_time = 0.0

    with torch.no_grad():

        # GPU warm-up
        sample, _ = next(iter(loader))
        model(sample.to(device))

        for X, y in loader:

            X = X.to(device)

            if device.type == "cuda":
                torch.cuda.synchronize()

            start = perf_counter()

            logits = model(X)

            predictions = logits.argmax(dim=1)

            if device.type == "cuda":
                torch.cuda.synchronize()

            total_time += perf_counter() - start

            actual.extend(y.tolist())

            predicted.extend(
                predictions.cpu().tolist()
            )

    return actual, predicted, total_time

if __name__ == "__main__":

    model, checkpoint = load_model()

    test_loader = load_test_data(checkpoint)

    actual, predicted, total_time = evaluate(
        model, test_loader
    )

    accuracy = accuracy_score(actual, predicted)

    precision = precision_score(
        actual, predicted,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        actual, predicted,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        actual, predicted,
        average="macro",
        zero_division=0
    )

    print("\nFinal CNN Test Results")
    print("-" * 35)

    print("Model: SoundStoryCNNV2")
    print("Best epoch:", checkpoint["epoch"])
    print("Test recordings:", len(actual))

    print(f"Accuracy: {accuracy * 100:.2f}%")
    print(f"Macro precision: {precision * 100:.2f}%")
    print(f"Macro recall: {recall * 100:.2f}%")
    print(f"Macro F1: {f1 * 100:.2f}%")

    print(f"Prediction time: {total_time:.4f}s")

    print(
        f"Average prediction time: "
        f"{total_time / len(actual) * 1000:.4f} ms"
    )