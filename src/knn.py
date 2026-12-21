import numpy as np
from collections import Counter


class KNN:

    def __init__(self, k=3):
        self.k = k

    def fit(self, X, y):
        self.X_train = X
        self.y_train = y

    def predict_one(self, x):

        distances = np.sqrt(
            np.sum((self.X_train - x) ** 2, axis=1)
        )

        indices = np.argsort(distances)[:self.k]

        labels = self.y_train[indices]

        votes = Counter(labels)

        return votes.most_common(1)[0][0]

    def predict(self, X):

        predictions = []

        for x in X:
            predictions.append(self.predict_one(x))

        return np.array(predictions)


if __name__ == "__main__":

    X_train = np.array([
        [1, 2],
        [2, 3],
        [3, 2],
        [8, 9],
        [9, 8],
        [10, 9]
    ])

    y_train = np.array([0, 0, 0, 1, 1, 1])

    model = KNN(k=3)

    model.fit(X_train, y_train)

    X_test = np.array([
        [2, 2],
        [9, 9]
    ])

    predictions = model.predict(X_test)

    print("Predictions:", predictions)