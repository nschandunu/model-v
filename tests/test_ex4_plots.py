"""Checks for src/ex4_plots.py on a small made-up summary (no training, no real results needed)"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest
from PIL import Image

from src.ex4_plots import (
    group_rows,
    label,
    plot_group,
    plot_val_acc_vs_cost,
    plot_val_acc_vs_params,
)


def entry(channels, groups, params, acc, depth=None):
    return {"group": groups, "channels": list(channels), "depth": depth or len(channels), "params": params,
            "macs_per_image": params * 50, "val_acc_at_best": acc, "train_loss_at_best": 0.7,
            "final_train_loss": 0.3, "time_per_epoch_s": params / 1000}


@pytest.fixture
def summary():
    yield {
        "w32_64": entry((32, 64), ["width", "depth"], 60_362, 70.0),
        "w64_128": entry((64, 128), ["width"], 157_578, 72.0),
        "w16_32": entry((16, 32), ["width"], 25_578, 68.0),
        "d32_64_128": entry((32, 64, 128), ["depth"], 113_738, 75.0),
        "d32": entry((32,), ["depth"], 82_826, 65.0),
    }
    plt.close("all")


def test_groups_are_ordered_and_share_the_base(summary):
    assert [r for r, _ in group_rows(summary, "width")] == ["w16_32", "w32_64", "w64_128"]
    assert [r for r, _ in group_rows(summary, "depth")] == ["d32", "w32_64", "d32_64_128"]
    assert label(summary["w64_128"]) == "64→128"


def test_unknown_group_is_rejected(summary):
    with pytest.raises(ValueError):
        group_rows(summary, "height")
    with pytest.raises(ValueError):
        plot_val_acc_vs_cost(summary, cost="seconds")


@pytest.mark.parametrize("draw", [
    lambda s, p: plot_group(s, "width", p),
    lambda s, p: plot_group(s, "depth", p),
    lambda s, p: plot_val_acc_vs_params(s, p),
    lambda s, p: plot_val_acc_vs_cost(s, "macs_per_image", p),
    lambda s, p: plot_val_acc_vs_cost(s, "time_per_epoch_s", p),
])
def test_figures_are_saved(summary, tmp_path, draw):
    path = tmp_path / "figure.png"
    fig = draw(summary, path)
    assert fig.axes and path.stat().st_size > 10_000
    with Image.open(path) as image:
        assert image.size[0] > 500
