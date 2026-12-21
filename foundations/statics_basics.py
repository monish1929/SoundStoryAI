import math

def mean(data):
    return sum(data) / len(data)


def variance(data):
    mu = mean(data)
    total = 0

    for x in data:
        total += (x - mu) ** 2

    return total / len(data)


def standard_deviation(data):
    return math.sqrt(variance(data))


data = [2, 4, 6, 8, 10]

print("Mean:", mean(data))
print("Variance:", variance(data))
print("Standard deviation:", standard_deviation(data))


w = 8
learning_rate = 0.1

for i in range(50):

    loss = (w - 3) ** 2

    gradient = 2 * (w - 3)

    w = w - learning_rate * gradient

    print("Iteration:", i + 1,
          "Weight:", w,
          "New loss:", (w - 3) ** 2)

print("Final weight:", w)