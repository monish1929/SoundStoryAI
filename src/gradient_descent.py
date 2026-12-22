x = 2.0
y = 10.0

w = 3.0
b = 1.0

learning_rate = 0.05

for epoch in range(10):

    # Forward propagation
    prediction = w * x + b

    # Calculate loss
    loss = (prediction - y) ** 2

    # Backpropagation
    dw = 2 * (prediction - y) * x
    db = 2 * (prediction - y)

    # Gradient descent
    w = w - learning_rate * dw
    b = b - learning_rate * db

    print(
        f"Epoch: {epoch + 1}, "
        f"Prediction: {prediction:.4f}, "
        f"Loss: {loss:.6f}"
    )

print("Final weight:", w)
print("Final bias:", b)
print("Final prediction:", w * x + b)


#manual gradient descent