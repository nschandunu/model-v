"""
augment.py - training-only data augmentation, Exercise 3 (owner: Member B)

light: random shift up to 4 px + horizontal flip
full:  light + random rotation up to +/-10 degrees
Only the 45,000 training images are augmented. Validation and test images never are.
"""

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from src.data import MEAN, STD, get_dataloaders


def build_train_transform(kind="light"):
    """light: random shift up to 4 px + horizontal flip.    full: light + rotation up to +/-10 degrees."""
    steps = [transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip()]
    if kind == "full":
        steps.append(transforms.RandomRotation(10))
    steps += [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    return transforms.Compose(steps)


def get_augmented_dataloaders(kind="light", batch_size=128, val_size=5000, seed=42, data_dir="data/raw"):
    """Same 45k / 5k split as get_dataloaders(); only the 45k training images are augmented.
    Validation and test loaders are returned unchanged."""
    plain_train, val_loader, test_loader = get_dataloaders(batch_size, val_size, seed, data_dir)
    train_idx = list(plain_train.dataset.indices)  # the exact Exercise 1 training indices
    aug_set = datasets.CIFAR10(data_dir, train=True, download=True, transform=build_train_transform(kind))
    g = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(Subset(aug_set, train_idx), batch_size=batch_size, shuffle=True, generator=g)
    return train_loader, val_loader, test_loader