from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from train_knn import load_dataset, split_dataset
from metrics import confusion_matrix, evaluate_metrics
from time import perf_counter


if __name__ == "__main__":

    X, y, folds = load_dataset()

    (
        X_train, y_train,
        X_val, y_val,
        X_test, y_test
    ) = split_dataset(X, y, folds)

    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)

    X_test = scaler.transform(X_test)

    model = SVC(
        kernel="rbf",
        C=10,
        gamma=0.01
    )

    model.fit(X_train, y_train)

    start = perf_counter()

    predictions = model.predict(X_test)

    prediction_time = perf_counter() - start

    matrix = confusion_matrix(
        y_test,
        predictions,
        num_classes=50
    )

    results = evaluate_metrics(matrix)

    print("\nFinal SVC Test Results")
    print("-" * 35)

    for name, value in results.items():

        print(f"{name}: {value * 100:.2f}%")

    print(f"Prediction time: {prediction_time:.4f}s")