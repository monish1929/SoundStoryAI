import numpy as np


def gini_impurity(y):

    labels, counts = np.unique(
        y, return_counts=True
    )

    probabilities = counts / len(y)

    gini = 1 - np.sum(probabilities ** 2)

    return gini


if __name__ == "__main__":

    y1 = [0, 0, 0, 0]
    y2 = [0, 0, 0, 1]
    y3 = [0, 0, 1, 1]

    print("Pure node:", gini_impurity(y1))

    print("Mixed node:", gini_impurity(y2))

    print("Highly mixed node:", gini_impurity(y3))