"""
data.py - CIFAR-10 loaders shared by every exercise (owner: Member A)
Same preprocessing and the same 45,000 / 5,000 split as Exercises 1 and 2,
so every Exercise 3 run trains and validates on exactly the same images.
"""
import numpy as np
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)
CLASSES = ("airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck")


def plain_transform():
    """ToTensor + Normalize, no augmentation (validation, test, plain training)."""
    return transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


def split_indices(val_size=5000, seed=42, n=50000):
    """The exact Exercise 1 split: the first val_size of a seeded permutation are validation."""
    idx = np.random.RandomState(seed).permutation(n)
    return idx[val_size:].tolist(), idx[:val_size].tolist()


def get_dataloaders(batch_size=128, val_size=5000, seed=42, data_dir="data/raw"):
    """Returns (train_loader, val_loader, test_loader).
    train_loader.dataset is a Subset, so B can reuse train_loader.dataset.indices."""
    train_idx, val_idx = split_indices(val_size, seed)
    full = datasets.CIFAR10(data_dir, train=True, download=True, transform=plain_transform())
    test = datasets.CIFAR10(data_dir, train=False, download=True, transform=plain_transform())
    train_loader = DataLoader(Subset(full, train_idx), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(Subset(full, val_idx), batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, test_loader