"""
compare_plots.py - MLP vs CNN figures, Exercise 2 (owner: Member C)

What this file gives the team:
    plot_loss_comparison()   both models' training and validation loss on one axis
    plot_comparison_bars()   test accuracy and parameter count, side by side
"""

import matplotlib.pyplot as plt


def _finish(fig, save_path):
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200)  # save BEFORE show, or the file is blank
    plt.show()


def plot_loss_comparison(hist_mlp, hist_cnn, save_path=None,
                         title="Training and validation loss: MLP vs CNN"):
    """Solid = validation loss, dashed = training loss; one colour per model."""
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for name, h, colour in [("MLP", hist_mlp, "tab:orange"), ("CNN", hist_cnn, "tab:blue")]:
        ep = range(1, len(h["val_loss"]) + 1)
        ax.plot(ep, h["val_loss"], color=colour, label=f"{name} validation")
        ax.plot(ep, h["train_loss"], color=colour, linestyle="--", label=f"{name} training")
        ax.axvline(h["best_epoch"], color=colour, linestyle=":", alpha=0.6)  # each model's best epoch
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-entropy loss")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()
    _finish(fig, save_path)


def plot_comparison_bars(metrics_mlp, metrics_cnn, save_path=None):
    """Left: test accuracy (%). Right: trainable parameters on a log scale (they differ ~28x)."""
    names = ["MLP", "CNN"]
    colours = ["tab:orange", "tab:blue"]
    acc = [metrics_mlp["test"]["accuracy"] * 100, metrics_cnn["test"]["accuracy"] * 100]
    params = [metrics_mlp["params"], metrics_cnn["params"]]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8, 3.6))
    a1.bar(names, acc, color=colours)
    a1.set_ylabel("Test accuracy (%)")
    a1.set_ylim(0, 100)
    a1.set_title("Test accuracy")
    for i, v in enumerate(acc):
        a1.text(i, v + 2, f"{v:.1f}%", ha="center")

    a2.bar(names, params, color=colours)
    a2.set_yscale("log")
    a2.set_ylabel("Trainable parameters (log scale)")
    a2.set_title("Model size")
    for i, v in enumerate(params):
        a2.text(i, v * 1.15, f"{v:,}", ha="center")
    _finish(fig, save_path)


def plot_training_curves(histories, title, save_path=None):
    """Exercise 4: one panel per model, side by side, sharing the loss axis.

    histories maps a label (e.g. "1 conv (32)") to a history dict from history_<run>.json.
    In each panel: dashed = training loss, solid = validation loss, dotted = best epoch
    (lowest validation loss). Works for any number of models. Returns the figure.
    """
    if not histories:
        raise ValueError("histories is empty: nothing to plot")
    fig, axes = plt.subplots(1, len(histories), figsize=(4.2 * len(histories), 4.2),
                             sharey=True, squeeze=False)
    for i, (ax, (label, h)) in enumerate(zip(axes[0], histories.items())):
        colour = f"C{i}"  # one colour per model, as in plot_loss_comparison()
        n_epochs = len(h["val_loss"])
        ep = range(1, n_epochs + 1)
        ax.plot(ep, h["train_loss"], color=colour, linestyle="--", label="training")
        ax.plot(ep, h["val_loss"], color=colour, label="validation")
        ax.axvline(h["best_epoch"], color="grey", linestyle=":", label=f"best epoch ({h['best_epoch']})")
        step = max(1, n_epochs // 10)  # whole-number epoch ticks, about 10 per panel
        ax.set_xticks(range(step, n_epochs + 1, step))
        ax.set_xlabel("Epoch")
        ax.set_title(label)
        ax.grid(alpha=0.3)
        ax.legend()
    axes[0][0].set_ylabel("Cross-entropy loss")  # shared y axis, so label the first panel only
    fig.suptitle(title)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)  # save BEFORE show, or the file is blank
    plt.show()
    return fig
