import torch
import torch.nn as nn


class SoundStoryCNNV4(nn.Module):

    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv2d(
            1, 16, kernel_size=3, padding=1
        )

        self.conv2 = nn.Conv2d(
            16, 32, kernel_size=3, padding=1
        )

        self.conv3 = nn.Conv2d(
            32, 64, kernel_size=3, padding=1
        )

        self.pool = nn.MaxPool2d(2, 2)

        # New layer
        self.avg_pool = nn.AdaptiveAvgPool2d((4, 8))

        self.fc1 = nn.Linear(64 * 4 * 8, 128)
        self.dropout = nn.Dropout(p=0.3)
        self.fc2 = nn.Linear(128, 50)

    def forward(self, x):

        x = self.pool(torch.relu(self.conv1(x)))

        x = self.pool(torch.relu(self.conv2(x)))

        x = self.pool(torch.relu(self.conv3(x)))

        x = self.avg_pool(x)

        x = torch.flatten(x, start_dim=1)

        x = torch.relu(self.fc1(x))

        x = self.dropout(x)

        return self.fc2(x)

if __name__ == "__main__":

    model = SoundStoryCNNV4()

    X = torch.randn(1, 1, 64, 501)

    output = model(X)

    print("Output shape:", output.shape)

    print(
        "Total parameters:",
        sum(p.numel() for p in model.parameters())
    )