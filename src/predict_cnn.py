import torch
import librosa
import numpy as np

from time import perf_counter

from dataset import load_metadata
from mel_spectrogram import extract_mel
from evaluate_cnn import load_model, device


def preprocess_audio(file_path, checkpoint):

    audio, sr = librosa.load(
        file_path,
        sr=16000,
        mono=True
    )

    audio = librosa.util.fix_length(
        audio,
        size=80000
    )

    mel = extract_mel(audio, sr)

    mel = np.asarray(mel, dtype=np.float32)

    mean = checkpoint["mean"]
    std = checkpoint["std"]

    mel = (mel - mean) / (std + 1e-8)

    X = torch.from_numpy(mel).float()

    X = X.unsqueeze(0).unsqueeze(0)

    return X.to(device)


def predict_audio(file_path, model, checkpoint):

    X = preprocess_audio(file_path, checkpoint)

    with torch.no_grad():

        logits = model(X)

        probabilities = torch.softmax(logits, dim=1)

        scores, indices = torch.topk(
            probabilities,
            k=3,
            dim=1
        )

    return (
        scores[0].cpu().tolist(),
        indices[0].cpu().tolist()
    )


if __name__ == "__main__":

    model, checkpoint = load_model()

    df = load_metadata()

    label_map = dict(
        zip(df["target"], df["category"])
    )

    file_path = input(
        "Enter audio file path: "
    ).strip().strip('"')

    start = perf_counter()

    scores, indices = predict_audio(
        file_path, model, checkpoint
    )

    end = perf_counter()

    print("\nSoundStory AI - CNN Predictions")
    print("-" * 35)

    for score, index in zip(scores, indices):

        category = label_map[index]

        print(f"{category}: {score * 100:.2f}%")

    if scores[0] < 0.6:

        print("Status: Uncertain prediction")

    else:

        print("Status: Possible sound match")

    print(f"Inference time: {(end-start)*1000:.2f} ms")

    # Repeated inference benchmark
    print("\nRepeated inference benchmark")

    for i in range(5):

        start = perf_counter()

        scores, indices = predict_audio(
            file_path, model, checkpoint
        )

        end = perf_counter()

        print(
            f"Run {i + 1}: "
            f"{(end-start)*1000:.2f} ms"
        )