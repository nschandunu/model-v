"""Visualise CNN filters and feature maps"""

import matplotlib.pyplot as plt
import torch


def _finish(fig, save_path):
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=200, format="png")
    plt.show()
    return fig


def plot_filters(conv_layer, save_path=None,
                 title="CNN first-layer filters (32 filters, 3x3, RGB)"):
    """Show the 32 RGB filters from conv1 in a 4x8 grid"""
    weights = conv_layer.weight.detach().cpu()
    if weights.ndim != 4 or weights.shape[:2] != (32, 3):
        raise ValueError("Expected 32 filters with 3 input colour channels")

    span = (weights.max() - weights.min()).clamp_min(1e-8)
    weights = (weights - weights.min()) / span

    fig, axes = plt.subplots(4, 8, figsize=(8, 4.4))
    for ax, weight in zip(axes.flat, weights):
        ax.imshow(weight.permute(1, 2, 0))
        ax.axis("off")
    fig.suptitle(title)
    return _finish(fig, save_path)


@torch.no_grad()
def plot_feature_maps(model, image, layer, save_path=None, n=16,
                      title="Feature maps"):
    """Show what a CNN layer picks up from an input image"""
    if not isinstance(n, int) or not 1 <= n <= 16:
        raise ValueError("n must be an integer between 1 and 16")

    captured = {}

    def capture_output(module, inputs, output):
        captured["maps"] = output.detach().cpu()

    was_training = model.training
    hook = layer.register_forward_hook(capture_output)
    try:
        model.eval()
        device = next(model.parameters()).device
        model(image.unsqueeze(0).to(device))
    finally:
        hook.remove()
        model.train(was_training)

    if "maps" not in captured:
        raise ValueError("The selected layer did not run during the forward pass")
    maps = captured["maps"][0]
    if maps.ndim != 3 or maps.shape[0] < n:
        raise ValueError("The layer must output at least n spatial feature maps")

    fig, axes = plt.subplots(4, 4, figsize=(6, 6.4))
    for ax in axes.flat:
        ax.axis("off")
    for ax, feature_map in zip(axes.flat, maps[:n]):
        ax.imshow(feature_map, cmap="viridis")
    fig.suptitle(title)
    return _finish(fig, save_path)