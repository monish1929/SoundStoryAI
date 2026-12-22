import torch

print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("PyTorch CUDA version:", torch.version.cuda)

if torch.cuda.is_available():

    print("GPU:", torch.cuda.get_device_name(0))

    x = torch.tensor([1.0, 2.0, 3.0], device="cuda")

    print("Tensor:", x)
    print("Result:", x * 2)
    print("Device:", x.device)
