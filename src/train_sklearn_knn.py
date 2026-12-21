from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from train_knn import load_dataset, split_dataset
from train_knn import calculate_accuracy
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
    X_val = scaler.transform(X_val)

    model = KNeighborsClassifier(n_neighbors=7) 

    model.fit(X_train, y_train)

    start = perf_counter()

    predictions = model.predict(X_val)

    end = perf_counter()

    accuracy = calculate_accuracy(y_val, predictions)

    print(f"Validation accuracy: {accuracy:.2f}%")

    print(f"Prediction time: {end-start:.4f} seconds")