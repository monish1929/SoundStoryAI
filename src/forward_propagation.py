import torch
import torch
import torch.nn as nn
class SimpleNetwork(nn.Module):

    def __init__(self):
        super().__init__()

        self.fc1 = nn.Linear(3, 2)
        self.fc2 = nn.Linear(2, 2)

    def forward(self, x):

        x = self.fc1(x)
        x = torch.relu(x)
        x = self.fc2(x)

        return x


model = SimpleNetwork()

X = torch.tensor([2.0, 3.0, 4.0])

output = model(X)

print(model)
print("Network output:", output)
X = torch.tensor([2.0, 3.0, 4.0])

W1 = torch.tensor([
    [0.5, -0.2, 0.8],
    [-0.3, 0.4, 0.1]
])

b1 = torch.tensor([0.1, -0.2])

# Hidden layer
z1 = W1 @ X + b1

h1 = torch.relu(z1)

print("Hidden layer:", h1)

# Output layer
W2 = torch.tensor([
    [0.6, 0.4],
    [-0.2, 0.5]
])

b2 = torch.tensor([0.1, 0.2])

output = W2 @ h1 + b2

print("Final output:", output)
print("Total parameters:", sum(
    p.numel() for p in model.parameters()
))