"""
experiments.py - fair Exercise 3 and 4 runs and the single Exercise 3 test evaluation (owner: Member C)

What this file gives the team:
    load_ex2_config()   the Exercise 2 settings every Exercise 3 and 4 run must reuse
    run_experiment()    trains one model under identical conditions and saves its history
    evaluate_model()    accuracy and loss on any loader, in eval mode (dropout off)
    evaluate_final()    train / validation / test metrics for one final model (run once per model)

Every run uses the same seed, so every model starts from the same initial weights
and sees the training batches in the same order. Only the model or the training
images change between runs.
"""

import json
import os

import torch
from torch import nn

from src.data import CLASSES, get_dataloaders
from src.model import count_parameters
from src.training.train import evaluate_epoch, save_history, train_model
from src.utils.helpers import get_device, set_seed


def load_ex2_config(path):
    """lr, epochs, batch_size and seed from the official Exercise 2 run (cnn_history.json)."""
    with open(path) as f:
        cfg = json.load(f)["config"]
    return {key: cfg[key] for key in ("lr", "epochs", "batch_size", "seed")}


def run_experiment(name, make_model, train_loader, val_loader, cfg, root="../..", extra=None, tag="ex3"):
    """Train make_model() with the Exercise 2 settings.

    Saves the best-validation-loss weights to outputs/checkpoints/<tag>_<name>.pt and the
    history to outputs/metrics/<tag>/history_<name>.json. Returns the history dict.
    tag="ex3" (the default) keeps every Exercise 3 path exactly as before; Exercise 4 uses tag="ex4".
    """
    set_seed(cfg["seed"])  # same seed -> same initial weights for every run
    device, model = get_device(), make_model()
    os.makedirs(f"{root}/outputs/checkpoints", exist_ok=True)
    os.makedirs(f"{root}/outputs/metrics/{tag}", exist_ok=True)

    hist = train_model(model, train_loader, val_loader, epochs=cfg["epochs"], lr=cfg["lr"],
                       device=device, save_path=f"{root}/outputs/checkpoints/{tag}_{name}.pt")
    hist.update(config={**cfg, "name": name, "model": type(model).__name__, **(extra or {})},
                params=count_parameters(model), device=str(device))
    save_history(hist, f"{root}/outputs/metrics/{tag}/history_{name}.json")
    return hist


def evaluate_model(model, loader, device):
    """Accuracy and mean loss in eval mode. Reuses evaluate_epoch() from Exercise 1,
    which calls model.eval() (dropout off) and runs under torch.no_grad()."""
    loss, acc = evaluate_epoch(model, loader, nn.CrossEntropyLoss(), device)
    return {"accuracy": acc, "loss": loss}


@torch.no_grad()
def _per_class_accuracy(model, loader, device):
    correct, total = torch.zeros(len(CLASSES)), torch.zeros(len(CLASSES))
    model.eval()
    for images, labels in loader:
        preds = model(images.to(device)).argmax(dim=1).cpu()
        for c in range(len(CLASSES)):
            mask = labels == c
            total[c] += mask.sum()
            correct[c] += (preds[mask] == c).sum()
    return {name: float(correct[i] / total[i]) for i, name in enumerate(CLASSES)}


def evaluate_final(name, make_model, root="../..", data_dir=None, overwrite=False):
    """Evaluate one FINAL model on train, validation and test. Run once per model.

    Training accuracy is measured on PLAIN training images in eval mode, so dropout
    and augmentation don't make it look lower than it is. Refuses to run again if
    metrics_<name>.json already exists, so the test set can't be used twice by accident.
    """
    out_path = f"{root}/outputs/metrics/ex3/metrics_{name}.json"
    if os.path.exists(out_path) and not overwrite:
        raise FileExistsError(f"{out_path} exists: the test set was already used for '{name}'")

    device, model = get_device(), make_model()
    state = torch.load(f"{root}/outputs/checkpoints/ex3_{name}.pt", map_location=device)
    model.load_state_dict(state)
    model.to(device)

    plain_train, val_loader, test_loader = get_dataloaders(batch_size=128, seed=42,
                                                           data_dir=data_dir or f"{root}/data/raw")
    res = {split: evaluate_model(model, loader, device)
           for split, loader in [("train", plain_train), ("val", val_loader), ("test", test_loader)]}
    res["train_test_gap_pct_points"] = (res["train"]["accuracy"] - res["test"]["accuracy"]) * 100
    res["per_class_test_accuracy"] = _per_class_accuracy(model, test_loader, device)
    res["params"] = count_parameters(model)

    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    return res