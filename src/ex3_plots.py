"""Member D's Exercise 3 comparison plots, using saved results onlY"""

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
METRICS_DIR = ROOT / "outputs/metrics/ex3"
PLOTS_DIR = ROOT / "outputs/plots/ex3"
MODELS = (
    ("baseline", "Baseline", "R0: Baseline", "#2a78d6"),
    ("dropout", "Dropout", "R1: Dropout", "#eb6834"),
    ("augmentation", "Augmentation", "R2: Augmentation", "#1baf7a"),
    ("combined", "Dropout + aug", "R3: Combined", "#eda100"),
)

def _read(path):
    try:
        with path.open(encoding="utf-8-sig") as file:
            data = json.load(file)
    except FileNotFoundError:
        raise FileNotFoundError(f"Required saved results are missing: {path}") from None
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON in {path}: {error.msg}") from error
    if not isinstance(data, dict):
        raise TypeError(f"Expected a JSON object in {path}")
    return data

def _number(value):
    return type(value) in (int, float) and math.isfinite(value)

def _same(actual, expected, description):
    if not _number(actual) or not math.isclose(actual, expected, abs_tol=1e-6):
        raise ValueError(f"{description}: expected {expected}, got {actual}")

def load_results(metrics_dir=METRICS_DIR):
    """Read and cross-check the official mapping, summary, histories and metrics

    Accuracies in the summary are percentages; metrics use fractions
    Missing or inconsistent artifacts raise an error before a figure is created
    """
    folder = Path(metrics_dir)
    mapping = _read(folder / "final_runs.json")
    summary = _read(folder / "summary.json")
    histories = {}
    try:
        runs = [mapping[key] for key, _, _, _ in MODELS]
        if len(set(runs)) != 4:
            raise ValueError("final_runs.json must map four distinct final runs")
        for key, name, _, _ in MODELS:
            run = mapping[key]
            if not isinstance(run, str) or not run or Path(run).name != run or "/" in run or "\\" in run:
                raise ValueError(f"Invalid final run name for {key}: {run}")
            row = summary[name]
            if row["run"] != run:
                raise ValueError(f"{name}: summary run does not match final_runs.json")
            history = _read(folder / f"history_{run}.json")
            metrics = _read(folder / f"metrics_{run}.json")
            cfg = history["config"]
            for field, expected in {"epochs": 20, "seed": 42, "batch_size": 128, "lr": 0.001}.items():
                _same(cfg[field], expected, f"{run}: config {field}")
            if cfg["name"] != run:
                raise ValueError(f"{run}: history config name mismatch")
            for field in ("train_loss", "val_loss", "train_acc", "val_acc"):
                values = history[field]
                if not isinstance(values, list) or len(values) != 20 or not all(_number(v) for v in values):
                    raise ValueError(f"{run}: {field} must contain 20 finite numbers")
                if any(v < 0 or (field.endswith("acc") and v > 1) for v in values):
                    raise ValueError(f"{run}: {field} contains out-of-range values")
            best = history["best_epoch"]
            if type(best) is not int or best != history["val_loss"].index(min(history["val_loss"])) + 1:
                raise ValueError(f"{run}: best_epoch must select the minimum validation loss")
            _same(row["epochs"], 20, f"{run}: summary epochs")
            _same(row["best_epoch"], best, f"{run}: summary best_epoch")
            _same(row["best_val_loss"], history["val_loss"][best - 1], f"{run}: best loss")
            _same(row["val"], history["val_acc"][best - 1] * 100, f"{run}: chosen validation accuracy")
            for split in ("train", "val", "test"):
                accuracy = metrics[split]["accuracy"]
                if not _number(accuracy) or not 0 <= accuracy <= 1:
                    raise ValueError(f"{run}: invalid {split} accuracy")
                _same(row[split], accuracy * 100, f"{run}: {split} accuracy")
            gap = row["train"] - row["test"]
            _same(row["gap_pp"], gap, f"{run}: summary train-test gap (pp)")
            _same(metrics["train_test_gap_pct_points"], gap, f"{run}: saved train-test gap (pp)")
            for field in ("augmentation", "dropout_p"):
                expected = cfg.get(field)
                if row[field] != expected:
                    raise ValueError(f"{run}: summary {field} disagrees with history")
            if key in ("dropout", "combined"):
                _same(cfg["dropout_p"], mapping["dropout_p"], f"{run}: selected dropout")
            histories[name] = history
    except (KeyError, TypeError) as error:
        raise ValueError(f"Missing or malformed saved Exercise 3 data in {folder}: {error}") from error
    return summary, histories

def _save(fig, output_dir, filename):
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(folder / filename, dpi=200, format="png")
    return fig

def plot_val_loss_overlay(metrics_dir=METRICS_DIR, output_dir=PLOTS_DIR):
    """Save the 20-epoch R0–R3 validation-loss overlay and return its figure"""
    _, histories = load_results(metrics_dir)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for _, name, label, color in MODELS:
        history = histories[name]
        best = history["best_epoch"]
        ax.plot(range(1, 21), history["val_loss"], color=color,
                label=f"{label} (best epoch {best})")
        ax.plot(best, history["val_loss"][best - 1], "o", color=color)
    ax.set(xlabel="Epoch", ylabel="Validation loss (cross-entropy)",
           title="Validation loss: four final models", xlim=(1, 20))
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)
    return _save(fig, output_dir, "ex3_fig1_val_loss_overlay.png")

def plot_train_test_gap(metrics_dir=METRICS_DIR, output_dir=PLOTS_DIR):
    """Save signed train-minus-test accuracy gaps in percentage points"""
    summary, _ = load_results(metrics_dir)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    gaps = [summary[name]["gap_pp"] for _, name, _, _ in MODELS]
    bars = ax.bar([label for _, _, label, _ in MODELS], gaps,
                  color=[color for _, _, _, color in MODELS])
    ax.bar_label(bars, fmt="%.2f pp", padding=4)
    ax.axhline(0, color="grey", linewidth=0.8)
    ax.margins(y=0.2)
    ax.set(ylabel="Train − test accuracy (percentage points)",
           title="Generalisation gap: plain training images, evaluation mode")
    ax.text(0.5, -0.18, "A smaller gap alone does not imply better accuracy.",
            transform=ax.transAxes, ha="center", fontsize=9)
    return _save(fig, output_dir, "ex3_fig2_train_test_gap.png")