import numpy as np

def softmax(logits):

    shifted = logits - np.max(logits) # to prevent the overflow (numerical stabilization)

    exp_values = np.exp(shifted)

    probabilities = exp_values / np.sum(exp_values)

    return probabilities


logits = np.array([2.0, 1.0, 0.1])

probabilities = softmax(logits)

print("Logits:", logits)
print("Probabilities:", probabilities)
print("Sum:", np.sum(probabilities))
print("Predicted class:", np.argmax(probabilities))