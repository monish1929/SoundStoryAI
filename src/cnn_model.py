import torch
import torch.nn as nn


class SoundStoryCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)

        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)

        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)

        self.pool = nn.MaxPool2d(2, 2)

        self.fc1 = nn.Linear(64 * 8 * 62, 128)

        self.fc2 = nn.Linear(128, 50)

    def forward(self, x):

        x = self.pool(torch.relu(self.conv1(x)))

        x = self.pool(torch.relu(self.conv2(x)))

        x = self.pool(torch.relu(self.conv3(x)))

        x = torch.flatten(x, start_dim=1)

        x = torch.relu(self.fc1(x))

        x = self.fc2(x)

        return x

if __name__ == "__main__":

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = SoundStoryCNN().to(device)

    X = torch.randn(1, 1, 64, 501).to(device)

    with torch.no_grad():
        output = model(X)

    print("Device:", device)
    print("Input shape:", X.shape)
    print("Output shape:", output.shape)

    print("Total parameters:",
          sum(p.numel() for p in model.parameters()))