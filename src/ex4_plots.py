"""
ex4_plots.py - Exercise 4 width and depth figures (owner: Member D)

What this file gives the team:
    load_summary()            read an Exercise 4 summary.json
    plot_group()              validation accuracy and training loss across the width or depth group
    plot_val_acc_vs_params()  validation accuracy against model size, all five runs (six variations)
    plot_val_acc_vs_cost()    validation accuracy against compute (multiply-adds or time per epoch)

summary.json is keyed by run name. "group" is a list, because the base run (32 -> 64) belongs to
both the width and the depth comparison.
"""

import json

import matplotlib.pyplot as plt

GROUP_COLOURS = {"width": "#2a78d6", "depth": "#eb6834"}
GROUP_MARKERS = {"width": "o", "depth": "s"}
INK, MUTED, GRID = "#0b0b0b", "#898781", "#e1e0d9"


def load_summary(path):
    with open(path) as f:
        return json.load(f)


def label(entry):
    """Filters per conv layer as text, e.g. '16→32' or '32→64→128'."""
    return "→".join(str(c) for c in entry["channels"])


def group_rows(summary, group):
    """Runs in one group, ordered narrow -> wide (width) or shallow -> deep (depth)."""
    if group not in GROUP_COLOURS:
        raise ValueError(f"group must be 'width' or 'depth', not {group!r}")
    rows = [(run, s) for run, s in summary.items() if group in s["group"]]
    key = (lambda r: r[1]["params"]) if group == "width" else (lambda r: r[1]["depth"])
    return sorted(rows, key=key)


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, colors=MUTED)


def _finish(fig, save_path):
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")  # save BEFORE show, or the file is blank
    plt.show()
    return fig


def plot_group(summary, group, save_path=None):
    """Left: validation accuracy at the best epoch. Right: training loss at the best epoch and at
    the last epoch. One point per model in the group."""
    rows = group_rows(summary, group)
    if group == "width":
        xs = [f"{label(s)}\n{s['params']:,} params" for _, s in rows]
        xlabel = "Filters per conv layer (2 conv layers)"
    else:
        xs = [f"{s['depth']} conv\n{label(s)}" for _, s in rows]
        xlabel = "Number of conv layers"
    colour, marker = GROUP_COLOURS[group], GROUP_MARKERS[group]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.8))
    acc = [s["val_acc_at_best"] for _, s in rows]
    a1.plot(xs, acc, color=colour, marker=marker, ms=8, lw=2)
    for x, y in zip(xs, acc, strict=True):
        a1.annotate(f"{y:.2f}%", (x, y), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8.5)
    a1.set(xlabel=xlabel, ylabel="Validation accuracy at best epoch (%)", title=f"Validation accuracy by {group}")
    a1.margins(x=0.15, y=0.25)

    a2.plot(xs, [s["train_loss_at_best"] for _, s in rows], color=colour, marker=marker, ms=8, lw=2,
            label="at best epoch")
    a2.plot(xs, [s["final_train_loss"] for _, s in rows], color=colour, marker=marker, ms=7, lw=1.5, ls="--",
            mfc="white", label="at epoch 20")
    a2.set(xlabel=xlabel, ylabel="Training loss (cross-entropy)", title=f"Training loss by {group}")
    a2.legend(frameon=False, fontsize=8.5)
    for ax in (a1, a2):
        _style(ax)
    return _finish(fig, save_path)


def _scatter_groups(ax, summary, x_key, x_scale=1.0):
    for group in ("width", "depth"):
        rows = group_rows(summary, group)
        xs = [s[x_key] / x_scale for _, s in rows]
        ys = [s["val_acc_at_best"] for _, s in rows]
        ax.plot(xs, ys, color=GROUP_COLOURS[group], marker=GROUP_MARKERS[group], ms=8, lw=1.5,
                label=f"{group} ({', '.join(label(s) for _, s in rows)})")
    for s in summary.values():
        tag = label(s) + (" (base)" if len(s["group"]) > 1 else "")
        ax.annotate(tag, (s[x_key] / x_scale, s["val_acc_at_best"]), textcoords="offset points", xytext=(7, -3),
                    fontsize=8, color=INK)


def plot_val_acc_vs_params(summary, save_path=None):
    """All runs: validation accuracy at the best epoch against trainable parameters (log scale)."""
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    _scatter_groups(ax, summary, "params")
    ax.set_xscale("log")
    ax.set(xlabel="Trainable parameters (log scale)", ylabel="Validation accuracy at best epoch (%)",
           title="Validation accuracy against model size")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    _style(ax)
    return _finish(fig, save_path)


def plot_val_acc_vs_cost(summary, cost="macs_per_image", save_path=None):
    """All runs: validation accuracy against compute. cost is 'macs_per_image' (millions of
    multiply-adds per image, machine-independent) or 'time_per_epoch_s'."""
    if cost not in ("macs_per_image", "time_per_epoch_s"):
        raise ValueError("cost must be 'macs_per_image' or 'time_per_epoch_s'")
    scale, xlabel = ((1e6, "Multiply-adds per image (millions)") if cost == "macs_per_image"
                     else (1.0, "Training time per epoch (s, same machine)"))
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    _scatter_groups(ax, summary, cost, scale)
    ax.set(xlabel=xlabel, ylabel="Validation accuracy at best epoch (%)", title="Validation accuracy against compute")
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    _style(ax)
    return _finish(fig, save_path)
