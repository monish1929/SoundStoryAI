from sklearn.ensemble import RandomForestClassifier
from train_knn import load_dataset, split_dataset
from train_knn import calculate_accuracy
from time import perf_counter

def tune_rf(X_train, y_train, X_val, y_val):

    n_values = [100, 200, 300]
    depth_values = [10, 20, None]
    leaf_values = [1, 2, 4]

    best_accuracy = -1
    best_params = None

    for n in n_values:

        for depth in depth_values:

            for leaf in leaf_values:

                model = RandomForestClassifier(
                    n_estimators=n,
                    max_depth=depth,
                    min_samples_leaf=leaf,
                    random_state=42,
                    n_jobs=-1
                )

                model.fit(X_train, y_train)

                predictions = model.predict(X_val)

                accuracy = calculate_accuracy(
                    y_val, predictions
                )

                print(
                    f"Trees={n}, Depth={depth}, "
                    f"Leaf={leaf}, "
                    f"Accuracy={accuracy:.2f}%"
                )

                if accuracy > best_accuracy:

                    best_accuracy = accuracy

                    best_params = {
                        "n_estimators": n,
                        "max_depth": depth,
                        "min_samples_leaf": leaf
                    }

    return best_params, best_accuracy
if __name__ == "__main__":

    X, y, folds = load_dataset()

    (
        X_train, y_train,
        X_val, y_val,
        X_test, y_test
    ) = split_dataset(X, y, folds)

    best_params, best_accuracy = tune_rf(
        X_train,
        y_train,
        X_val,
        y_val
    )

    print("\nBest parameters:", best_params)

    print(f"Best accuracy: {best_accuracy:.2f}%")

   