from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from train_knn import load_dataset, split_dataset
from knn import KNN
from metrics import confusion_matrix, evaluate_metrics
from time import perf_counter


def evaluate_model(name, model, X_train, y_train,
                   X_val, y_val):

    start = perf_counter()

    model.fit(X_train, y_train)

    training_time = perf_counter() - start

    start = perf_counter()

    predictions = model.predict(X_val)

    prediction_time = perf_counter() - start

    matrix = confusion_matrix(
        y_val, predictions, num_classes=50
    )

    results = evaluate_metrics(matrix)

    print(f"\n{name}")
    print("-" * 35)

    for metric, value in results.items():

        print(f"{metric}: {value * 100:.2f}%")

    print(f"Training time: {training_time:.4f}s")

    print(f"Prediction time: {prediction_time:.4f}s")

    print(
        f"Average prediction time: "
        f"{prediction_time / len(X_val) * 1000:.4f} ms"
    )

    return results


if __name__ == "__main__":

    X, y, folds = load_dataset()

    (
        X_train, y_train,
        X_val, y_val,
        X_test, y_test
    ) = split_dataset(X, y, folds)

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)

    X_val_scaled = scaler.transform(X_val)

    knn = KNN(k=7)

    svc = SVC(
        kernel="rbf",
        C=10,
        gamma=0.01
    )

    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=20,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )

    evaluate_model(
        "Custom KNN",
        knn,
        X_train_scaled, y_train,
        X_val_scaled, y_val
    )

    evaluate_model(
        "SVC",
        svc,
        X_train_scaled, y_train,
        X_val_scaled, y_val
    )

    evaluate_model(
        "Random Forest",
        rf,
        X_train, y_train,
        X_val, y_val
    )