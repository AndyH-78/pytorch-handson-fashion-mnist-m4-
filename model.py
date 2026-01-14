# model.py
from torch import nn

class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        # Block 1
        self.layer1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        # Block 2
        self.layer2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        # Block 3
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(64 * 6 * 6, 600)
        self.drop = nn.Dropout(0.25)
        self.out = nn.Linear(600, 10)

    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.flatten(x)
        x = self.fc(x)
        x = self.drop(x)
        x = self.out(x)
        return x