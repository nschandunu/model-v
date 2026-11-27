"""Checks use copied JSON artifacts and temporary plots"""

import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest
from PIL import Image

from src.ex3_plots import (
    MODELS,
    load_results,
    plot_train_test_gap,
    plot_val_loss_overlay,
)


@pytest.fixture
def saved(tmp_path):
    source = Path(__file__).resolve().parents[1] / "outputs/metrics/ex3"
    folder = tmp_path / "metrics"
    folder.mkdir()
    for file in source.glob("*.json"):
        shutil.copyfile(file, folder / file.name)
    yield folder
    plt.close("all")

def change(folder, filename, update):
    path = folder / filename
    data = json.loads(path.read_text())
    update(data)
    path.write_text(json.dumps(data))

def test_official_mapping_and_plots(saved, tmp_path):
    summary, histories = load_results(saved)
    assert summary["Augmentation"]["run"] == "aug_light_rerun"
    out = tmp_path / "plots"
    overlay = plot_val_loss_overlay(saved, out)
    lines = overlay.axes[0].lines[::2]
    assert len(lines) == 4
    for line, (_, name, label, _) in zip(lines, MODELS, strict=True):
        assert list(line.get_xdata()) == list(range(1, 21))
        assert list(line.get_ydata()) == histories[name]["val_loss"]
        assert label in line.get_label()
    gaps = plot_train_test_gap(saved, out)
    assert [bar.get_height() for bar in gaps.axes[0].patches] == pytest.approx(
        [summary[name]["train"] - summary[name]["test"] for _, name, _, _ in MODELS]
    )
    for name in ("ex3_fig1_val_loss_overlay.png", "ex3_fig2_train_test_gap.png"):
        with Image.open(out / name) as image:
            assert image.format == "PNG"
            assert image.info["dpi"] == pytest.approx((200, 200), abs=0.01)
            image.verify()

@pytest.mark.parametrize("filename,update,message", [
    ("summary.json", lambda d: d["Baseline"].update(run="wrong"), "summary run"),
    ("summary.json", lambda d: d["Baseline"].update(gap_pp=99), "gap"),
    ("history_baseline.json", lambda d: d.update(val_loss=[1.0]), "20 finite"),
    ("history_baseline.json", lambda d: d["val_loss"].__setitem__(0, float("nan")), "finite"),
    ("history_baseline.json", lambda d: d.update(best_epoch=1), "minimum validation"),
    ("history_baseline.json", lambda d: d["config"].update(seed=7), "config seed"),
    ("summary.json", lambda d: d["Dropout"].update(dropout_p=0.25), "dropout_p"),
    ("metrics_baseline.json", lambda d: d["train"].update(accuracy=0.1), "train accuracy"),
    ("summary.json", lambda d: d.pop("Baseline"), "Missing"),
])
def test_rejects_mismatched_results(saved, tmp_path, filename, update, message):
    change(saved, filename, update)
    out = tmp_path / "plots"
    with pytest.raises(ValueError, match=message):
        plot_val_loss_overlay(saved, out)
    assert not out.exists()

def test_missing_history(saved):
    (saved / "history_baseline.json").unlink()
    with pytest.raises(FileNotFoundError, match="history_baseline"):
        load_results(saved)

def test_invalid_json(saved):
    (saved / "summary.json").write_text("{broken")
    with pytest.raises(ValueError, match="Invalid JSON"):
        load_results(saved)