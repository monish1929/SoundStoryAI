import torch

inputs = torch.tensor([2.0, 3.0, 4.0])
weights = torch.tensor([0.5, -0.2, 0.8])
bias = torch.tensor(0.1)

z = torch.dot(inputs, weights) + bias

output = torch.relu(z)

print("PyTorch neuron output:", output.item())