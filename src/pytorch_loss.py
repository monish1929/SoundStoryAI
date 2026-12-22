import torch
import torch.nn as nn

logits = torch.tensor([[2.0, 1.0, 0.1]])

target = torch.tensor([0])

probabilities = torch.softmax(logits, dim=1)

criterion = nn.CrossEntropyLoss()

loss = criterion(logits, target)

print("Logits:", logits)
print("Probabilities:", probabilities)
print("Loss:", loss.item())