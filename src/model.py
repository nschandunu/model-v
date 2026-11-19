"""
model.py - the models and parameter helpers shared by every exercise

What this file gives the team:
    MLP                  Exercise 1 baseline, three Linear layers (owner: Member B)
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
    def __init__(self, c1: int = 32, c2: int = 64, num_classes: int = 10):
        super().__init__()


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
