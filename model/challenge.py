"""
EECS 445 - Introduction to Machine Learning
Winter 2025 - Project 2

Challenge CNN - Transfer Learning from Source Model
    Uses the proven Source model architecture with transfer learning
    This approach was validated in Part 3 to achieve best performance
"""

import torch.nn as nn
import torch.nn.functional as F
from math import sqrt


__all__ = ["Challenge"]


class Challenge(nn.Module):
    def __init__(self) -> None:
        """
        Binary classifier using Source model architecture.
        Architecture mirrors Source model which was trained on 8 dog breeds.
        """
        super().__init__()

        # Same architecture as Source model (proven on dog images)
        # This follows the winning approach from Part 3
        self.conv1 = nn.Conv2d(3, 16, kernel_size=5, stride=2, padding=2)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(16, 64, kernel_size=5, stride=2, padding=2)
        self.conv3 = nn.Conv2d(64, 8, kernel_size=5, stride=2, padding=2)

        # Regularization: Dropout to prevent overfitting
        self.dropout = nn.Dropout(0.15)

        # Binary classification head (2 classes: Collie vs Golden Retriever)
        self.fc1 = nn.Linear(8 * 2 * 2, 2)

        self.init_weights()

    def init_weights(self):
        """Xavier-style initialization matching Source model."""
        for conv in [self.conv1, self.conv2, self.conv3]:
            n = conv.kernel_size[0] * conv.kernel_size[1] * conv.in_channels
            conv.weight.data.normal_(0.0, sqrt(1.0 / n))
            conv.bias.data.fill_(0.0)

        n = self.fc1.in_features
        self.fc1.weight.data.normal_(0.0, sqrt(1.0 / n))
        self.fc1.bias.data.fill_(0.0)

    def forward(self, x):
        """Forward pass with dropout regularization."""
        x = F.relu(self.conv1(x))
        x = self.pool(x)
        x = F.relu(self.conv2(x))
        x = self.pool(x)
        x = F.relu(self.conv3(x))
        x = x.view(x.size(0), -1)
        x = self.dropout(x)  # Apply dropout before FC layer
        x = self.fc1(x)
        return x
