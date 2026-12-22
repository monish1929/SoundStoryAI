import torch

x = torch.tensor(2.0)
y = torch.tensor(10.0)

w = torch.tensor(3.0, requires_grad=True)
b = torch.tensor(1.0, requires_grad=True)#requiregrad 

prediction = w * x + b

loss = (prediction - y) ** 2

# Backpropagation
loss.backward() #apply the chain derivative rule to find the W and bias

print("Prediction:", prediction.item())
print("Loss:", loss.item())
print("Weight gradient:", w.grad.item())
print("Bias gradient:", b.grad.item())