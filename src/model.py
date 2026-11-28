import torch
from torch import nn


class IntrusionDetectionModel(nn.Module):

    def __init__(self, input_features):

        super().__init__()

        self.fc1 = nn.Linear(input_features, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 32)
        self.output = nn.Linear(32, 1)

        self.relu = nn.ReLU()

    def forward(self, x):

        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.relu(self.fc3(x))

        x = self.output(x)

        return x


def create_model(input_features, device):

    model = IntrusionDetectionModel(input_features)

    return model.to(device)