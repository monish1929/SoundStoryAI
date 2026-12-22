import torch
import torch.nn as nn

from pathlib import Path
from time import perf_counter

from cnn_model_v2 import SoundStoryCNNV2
from cnn_dataset import create_dataloaders
import random
from augmentation import augment_spectrograms

def train_one_epoch(model, loader, criterion,
                    optimizer, device):

    model.train()

    total_loss = 0
    correct = 0
    total = 0

    for X, y in loader:

        X = X.to(device)
        y = y.to(device)
        X = augment_spectrograms(X)
        optimizer.zero_grad()

        # Forward propagation
        logits = model(X)

        # Calculate loss
        loss = criterion(logits, y)

        # Backpropagation
        loss.backward()

        # Update parameters
        optimizer.step()

        predictions = logits.argmax(dim=1)

        total_loss += loss.item() * y.size(0)
        correct += (predictions == y).sum().item()
        total += y.size(0)

    return total_loss / total, 100 * correct / total

def validate(model, loader, criterion, device):

    model.eval()

    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():

        for X, y in loader:

            X = X.to(device)
            y = y.to(device)

            logits = model(X)

            loss = criterion(logits, y)

            predictions = logits.argmax(dim=1)

            total_loss += loss.item() * y.size(0)
            correct += (predictions == y).sum().item()
            total += y.size(0)

    return total_loss / total, 100 * correct / total

if __name__ == "__main__":

    random.seed(42)
    torch.manual_seed(42)
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Training device:", device)

    train_loader, val_loader, mean, std = (
        create_dataloaders(batch_size=32)
    )

    model = SoundStoryCNNV2().to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )

    epochs = 20

    best_accuracy = -1

    checkpoint_dir = (
        Path(__file__).resolve().parents[1]
        / "checkpoints"
    )

    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    start = perf_counter()

    for epoch in range(epochs):

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion,
            optimizer, device
        )

        val_loss, val_acc = validate(
            model, val_loader, criterion, device
        )

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.2f}% | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.2f}%"
        )

        if val_acc > best_accuracy:

            best_accuracy = val_acc

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "mean": mean,
                    "std": std,
                    "epoch": epoch + 1,
                    "validation_accuracy": val_acc
                },
                checkpoint_dir / "cnn_model_v3.pth"
            )

            print("Best model saved!")

    print(f"Best validation accuracy: {best_accuracy:.2f}%")
    print(f"Training time: {perf_counter() - start:.2f}s")