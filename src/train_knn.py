from pathlib import Path
import numpy as np
from scalar import StandardScaler
from knn import KNN
from metrices import confusion_matrix

DATASET_PATH = (
    Path(__file__).resolve().parent.parent
    / "data" / "processed" / "mfcc_dataset.npz"
)
def tune_knn(X_train, y_train, X_val, y_val):

    k_values = [1, 3, 5, 7, 9, 11, 15, 21]

    best_k = None
    best_accuracy = -1

    results = []

    for k in k_values:

        model = KNN(k=k)

        model.fit(X_train, y_train)

        predictions = model.predict(X_val)

        accuracy = calculate_accuracy(
            y_val, predictions
        )

        results.append(accuracy)

        print(f"K = {k}: Accuracy = {accuracy:.2f}%")

        if accuracy > best_accuracy:

            best_accuracy = accuracy
            best_k = k

    return best_k, best_accuracy, k_values, results
def calculate_accuracy(y_true, y_pred):

    correct = np.sum(y_true == y_pred)

    total = len(y_true)

    return (correct / total) * 100
def load_dataset():

    with np.load(DATASET_PATH) as data:

        X = data["X"]
        y = data["y"]
        folds = data["folds"]

    return X, y, folds

def split_dataset(X, y, folds):

    train_mask = folds <= 3
    val_mask = folds == 4
    test_mask = folds == 5

    X_train = X[train_mask]
    y_train = y[train_mask]

    X_val = X[val_mask]
    y_val = y[val_mask]

    X_test = X[test_mask]
    y_test = y[test_mask]

    return (
        X_train, y_train,
        X_val, y_val,
        X_test, y_test
    )

if __name__ == "__main__":

    X, y, folds = load_dataset()

    (
        X_train, y_train,
        X_val, y_val,
        X_test, y_test
    ) = split_dataset(X, y, folds)

    print("Training features:", X_train.shape)
    print("Training labels:", y_train.shape)

    print("Validation features:", X_val.shape)
    print("Validation labels:", y_val.shape)

    print("Testing features:", X_test.shape)
    print("Testing labels:", y_test.shape)
    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)

    X_val = scaler.transform(X_val)

    X_test = scaler.transform(X_test)

    print("\nAfter standardization:")

    print("Mean:", np.round(
        np.mean(X_train, axis=0), 4
    ))

    print("Std:", np.round(
        np.std(X_train, axis=0), 4
    ))

    model = KNN(k=3)

    model.fit(X_train, y_train)

    print("\nModel trained successfully!")

    predictions = model.predict(X_val)

    print("Prediction shape:", predictions.shape)

    print("Predicted labels:", predictions[:10])
    print("Actual labels:", y_val[:10])
    accuracy = calculate_accuracy(y_val, predictions)

    print(f"Validation accuracy: {accuracy:.2f}%")
    matrix = confusion_matrix(
        y_val,
        predictions,
        num_classes=50
    )

    print("Confusion matrix shape:", matrix.shape)

    print("Total predictions:", np.sum(matrix))

    print("Correct predictions:", np.trace(matrix))

    best_k, best_accuracy, k_values, results = tune_knn(
        X_train,
        y_train,
        X_val,
        y_val
    )

    print("\nBest K:", best_k)

    print(f"Best accuracy: {best_accuracy:.2f}%")