"""
model.py - the models and parameter helpers shared by every exercise

What this file gives the team:
    MLP                  Exercise 1 baseline, three Linear layers (owner: Member B)
    CNN                  Exercise 2 baseline, two Conv2d + one Linear (owner: Member A)
    CNNDropout           Exercise 3, the CNN with dropout before fc (owner: Member A)
    CNNFlex              Exercise 4, configurable width and depth (owner: Member B)
    count_parameters()   total number of trainable parameters in a model
    parameter_table()    (name, shape, count) for every trainable tensor

MLP, count_parameters() and parameter_table() are the same definitions used in
notebooks/B_model.ipynb and notebooks/Exercise1_MLP.ipynb (same layer names, so
Exercise 1 checkpoints still load). Do not change them: Exercise 1 must stay reproducible.
"""

import torch
from torch import nn


class MLP(nn.Module):
    """This is the three layer MLP model"""

    def __init__(
        self,
        hidden1: int = 512,
        hidden2: int = 256,
        num_classes: int = 10,
        input_dim: int = 3 * 32 * 32,
    ):
        super().__init__()

        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(input_dim, hidden1)
        self.fc2 = nn.Linear(hidden1, hidden2)
        self.fc3 = nn.Linear(hidden2, num_classes)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns 10 raw class scores for each input image"""
        x = self.flatten(x)

        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))

        return self.fc3(x)


class CNN(nn.Module):
    """Three-layer CNN baseline for Exercise 2.

    Input [B, 3, 32, 32] -> conv1 -> ReLU -> pool -> conv2 -> ReLU -> pool
    -> flatten -> fc -> logits [B, num_classes].

    Trainable layers: conv1, conv2, fc (two Conv2d + one Linear).
    ReLU, MaxPool and Flatten have no weights, so they are not trainable layers.
    Returns raw logits (no softmax), like the MLP, because CrossEntropyLoss
    applies log-softmax itself.

    c1 and c2 are the number of filters in conv1 and conv2. The defaults
    (32, 64) are the agreed baseline with 60,362 trainable parameters;
    Exercise 4 passes other widths.
    """

    def __init__(self, c1: int = 32, c2: int = 64, num_classes: int = 10):
        super().__init__()

        # 3x3 filters with padding=1 keep the height and width unchanged
        self.conv1 = nn.Conv2d(3, c1, kernel_size=3, padding=1)    # trainable layer 1: 32x32 stays 32x32
        self.conv2 = nn.Conv2d(c1, c2, kernel_size=3, padding=1)   # trainable layer 2: 16x16 stays 16x16
        self.pool = nn.MaxPool2d(kernel_size=2)                    # keeps the max of each 2x2 block: halves H and W
        self.relu = nn.ReLU()
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(c2 * 8 * 8, num_classes)               # trainable layer 3: two poolings, 32 -> 16 -> 8

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns raw class scores [B, num_classes] for a batch of images [B, 3, 32, 32]"""
        x = self.pool(self.relu(self.conv1(x)))    # [B, c1, 32, 32] -> [B, c1, 16, 16]
        x = self.pool(self.relu(self.conv2(x)))    # [B, c2, 16, 16] -> [B, c2, 8, 8]
        x = self.flatten(x)                        # [B, c2 * 8 * 8]  (4,096 at the default c2=64)
        return self.fc(x)                          # [B, num_classes]


class CNNDropout(CNN):
    """Exercise 2 CNN + dropout between flatten and fc (Exercise 3, owner: Member A).

    Same three trainable layers and same 60,362 parameters (dropout has no weights).
    Dropout is active in model.train() and switched off by model.eval().
    """

    def __init__(self, c1: int = 32, c2: int = 64, num_classes: int = 10, p: float = 0.5):
        super().__init__(c1, c2, num_classes)
        self.dropout = nn.Dropout(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(self.relu(self.conv1(x)))    # [B, 32, 16, 16]
        x = self.pool(self.relu(self.conv2(x)))    # [B, 64, 8, 8]
        x = self.dropout(self.flatten(x))          # zero a fraction p of the 4,096 features while training
        return self.fc(x)                          # [B, 10] logits


class CNNFlex(nn.Module):
    """Configurable CNN for Exercise 4 (owner: Member B).

    channels = filters per conv layer, e.g. (32, 64). len(channels) = depth.
    Each block: 3x3 conv (padding 1) -> ReLU -> 2x2 max pool. Then flatten -> one linear layer.
    CNNFlex((32, 64)) has the same layers and the same 60,362 parameters as the Exercise 2 CNN.
    """

    def __init__(self, channels=(32, 64), num_classes: int = 10):
        super().__init__()
        layers, c_in = [], 3
        for c_out in channels:
            layers += [nn.Conv2d(c_in, c_out, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2)]
            c_in = c_out
        self.features = nn.Sequential(*layers)
        side = 32 // (2 ** len(channels))  # each pool halves the size: 32 -> 16 -> 8 -> 4
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(c_in * side * side, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.flatten(self.features(x)))


def count_parameters(model: nn.Module) -> int:
    """Returns the total no.of trainable parameters"""
    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )


def parameter_table(model: nn.Module) -> list[tuple]:
    """Returns the name, shape and count of every trainable tensor"""
    return [
        (name, tuple(parameter.shape), parameter.numel())
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    ]
