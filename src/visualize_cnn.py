import torch
import matplotlib.pyplot as plt

from evaluate_cnn import load_model
from predict_cnn import preprocess_audio
from dataset import load_metadata


def extract_feature_maps(model, X):

    with torch.no_grad():

        x1 = torch.relu(model.conv1(X))

        p1 = model.pool(x1)

        x2 = torch.relu(model.conv2(p1))

        p2 = model.pool(x2)

        x3 = torch.relu(model.conv3(p2))

        logits = model(X)

    return x1, x2, x3, logits


def plot_feature_maps(features, title):

    features = features.detach().cpu().numpy()

    fig, axes = plt.subplots(
        2, 4,
        figsize=(14, 6)
    )

    fig.suptitle(title)

    for i, ax in enumerate(axes.flat):

        ax.imshow(
            features[0, i],
            aspect="auto",
            origin="lower",
            cmap="magma"
        )

        ax.set_title(f"Filter {i + 1}")

        ax.axis("off")

    plt.tight_layout()


if __name__ == "__main__":

    model, checkpoint = load_model()

    file_path = input(
        "Enter audio file path: "
    ).strip().strip('"')

    X = preprocess_audio(file_path, checkpoint)

    x1, x2, x3, logits = extract_feature_maps(model, X)

    print("Input shape:", X.shape)
    print("Conv1 shape:", x1.shape)
    print("Conv2 shape:", x2.shape)
    print("Conv3 shape:", x3.shape)
    print("Output shape:", logits.shape)

    # Figure 1: Input Mel spectrogram
    plt.figure(figsize=(12, 4))

    plt.imshow(
        X[0, 0].cpu().numpy(),
        aspect="auto",
        origin="lower",
        cmap="magma"
    )

    plt.title("Input Mel Spectrogram")
    plt.xlabel("Time frames")
    plt.ylabel("Mel frequency bands")

    plt.colorbar(label="Standardized intensity")
    plt.tight_layout()

    # Figures 2, 3 and 4: Convolution feature maps
    plot_feature_maps(
        x1,
        "Convolution Layer 1"
    )

    plot_feature_maps(
        x2,
        "Convolution Layer 2"
    )

    plot_feature_maps(
        x3,
        "Convolution Layer 3"
    )

    # Calculate prediction probabilities
    probabilities = torch.softmax(logits, dim=1)

    scores, indices = torch.topk(
        probabilities,
        k=5,
        dim=1
    )

    scores = scores[0].cpu().numpy()
    indices = indices[0].cpu().tolist()

    df = load_metadata()

    label_map = dict(
        zip(df["target"], df["category"])
    )

    labels = [label_map[i] for i in indices]

    # Figure 5: Final predictions
    plt.figure(figsize=(9, 5))

    plt.barh(
        labels,
        scores * 100,
        color="steelblue"
    )

    plt.gca().invert_yaxis()

    plt.xlabel("Predicted probability (%)")
    plt.title("CNN Top 5 Predictions")

    plt.xlim(0, 100)

    plt.tight_layout()

    plt.show()