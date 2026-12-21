from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from train_knn import load_dataset, split_dataset
from train_knn import calculate_accuracy

def tune_svc(X_train, y_train, X_val, y_val):

    c_values = [0.1, 1, 10, 100]
    gamma_values = [0.001, 0.01, 0.1, 1, "scale"]

    best_accuracy = -1
    best_params = None

    for c in c_values:

        for gamma in gamma_values:

            model = SVC(
                kernel="rbf",
                C=c,
                gamma=gamma
            )

            model.fit(X_train, y_train)

            predictions = model.predict(X_val)

            accuracy = calculate_accuracy(
                y_val, predictions
            )

            print(
                f"C={c}, Gamma={gamma}, "
                f"Accuracy={accuracy:.2f}%"
            )

            if accuracy > best_accuracy:

                best_accuracy = accuracy

                best_params = {
                    "C": c,
                    "gamma": gamma
                }

    return best_params, best_accuracy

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

    best_params, best_accuracy = tune_svc(
        X_train,
        y_train,
        X_val,
        y_val
    )

    print("\nBest parameters:", best_params)
    print(f"Best accuracy: {best_accuracy:.2f}%")