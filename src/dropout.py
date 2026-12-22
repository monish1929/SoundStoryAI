import numpy as np


def dropout(x, p=0.3, training=True):

    if not training:
        return x

    mask = np.random.rand(*x.shape) >= p

    output = x * mask / (1 - p)

    return output


x = np.array([2.0, 4.0, 6.0, 8.0])

print("Original:", x)

print("Training:", dropout(x, p=0.5))

print("Inference:", dropout(x, p=0.5, training=False))