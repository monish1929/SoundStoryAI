def dot_product(a, b):
    total = 0

    for i in range(len(a)):
        total += a[i] * b[i]

    return total

print(dot_product([2, 3, 4], [1, 2, 3]))



import math

def dot_product(a, b):
    total = 0

    for i in range(len(a)):
        total += a[i] * b[i]

    return total


def magnitude(a):
    total = 0

    for i in range(len(a)):
        total += a[i] ** 2

    return math.sqrt(total)


def cosine_similarity(a, b):
    dot = dot_product(a, b)
    mag = magnitude(a) * magnitude(b)

    if mag == 0:
        raise ValueError("Zero vector")

    return dot / mag


print(cosine_similarity([1, 2], [2, 4]))