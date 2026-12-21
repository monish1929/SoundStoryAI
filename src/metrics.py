import numpy as np


def confusion_matrix(y_true, y_pred, num_classes):

    matrix = np.zeros(
        (num_classes, num_classes),
        dtype=int
    )

    for actual, predicted in zip(y_true, y_pred):

        matrix[actual][predicted] += 1

    return matrix


def evaluate_metrics(matrix):

    tp = np.diag(matrix)

    fp = np.sum(matrix, axis=0) - tp

    fn = np.sum(matrix, axis=1) - tp

    precision = tp / np.maximum(tp + fp, 1)

    recall = tp / np.maximum(tp + fn, 1)

    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) != 0
    )

    accuracy = np.sum(tp) / np.sum(matrix)

    return {
        "accuracy": accuracy,
        "macro_precision": np.mean(precision),
        "macro_recall": np.mean(recall),
        "macro_f1": np.mean(f1)
    }