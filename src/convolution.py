import numpy as np

def convolution(matrix, kernel):

    h, w = matrix.shape
    kh, kw = kernel.shape

    output_h = h - kh + 1
    output_w = w - kw + 1

    output = np.zeros((output_h, output_w))

    for i in range(output_h):

        for j in range(output_w):

            region = matrix[i:i+kh, j:j+kw]

            output[i, j] = np.sum(region * kernel)

    return output

matrix = np.array([
    [1, 1, 0, 0],
    [1, 1, 0, 0],
    [0, 0, 1, 1],
    [0, 0, 1, 1]
])

kernel = np.array([
    [1, 1],
    [1, 1]
])

print(convolution(matrix, kernel))