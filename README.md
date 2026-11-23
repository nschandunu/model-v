# Model-V

## Setup

The code was written for Python 3.11. Create and activate a virtual environment, then install the pinned packages from the repo root:

```
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS / Linux
pip install -r requirements.txt
```

CIFAR-10 (about 170 MB) is downloaded automatically into `data/raw/` the first time a notebook runs. The dataset is not stored in Git.

## Exercise 2: CNN

The notebook replaces the Exercise 1 MLP with a CNN that also has three trainable layers (two convolutional, one fully connected) and trains it with the same data split and settings as the MLP. It then compares the two models on accuracy, loss and parameter count, and plots the CNN's filters and feature maps.

### How to run

1. Open `notebooks/Exercise2_CNN.ipynb` from the `notebooks/` folder.
2. Run **Kernel → Restart & Run All**.

By default the notebook loads the group's official run (`outputs/checkpoints/best_cnn.pt` and `outputs/metrics/cnn_history.json`) and does not retrain. If the checkpoint is missing, or `RUN_TRAINING` is set to `True` in section 1, the CNN is trained from scratch and the checkpoint and history are overwritten. The MLP is never retrained here; its results are read from the Exercise 1 files.

### Expected runtime

Training the official run took 1,161 s, about **19.3 minutes on a CPU** (58 s per epoch, 20 epochs), according to `train_time_s` in `outputs/metrics/cnn_history.json`. Retraining on another machine will take a different time and give slightly different numbers.

### Data split

45,000 training / 5,000 validation / 10,000 test images, split with seed 42. This is the same split as Exercise 1.

### Files

Code. The notebook defines the model, training loop and plotting functions in its own cells, so it runs without importing anything from `src/`. The shared versions of the same code are in:

- `src/model.py`: `CNN` (and the Exercise 1 `MLP`)
- `src/training/train.py`: training and validation loops
- `src/visualise.py`: filter and feature-map plots
- `src/compare_plots.py`: MLP vs CNN loss and bar charts

Inputs from Exercise 1:

- `outputs/metrics/history.json`, `outputs/metrics/metrics.json`

Outputs:

- `outputs/checkpoints/best_cnn.pt`: best-epoch weights (lowest validation loss)
- `outputs/metrics/cnn_history.json`: per-epoch loss and accuracy, best epoch, training time
- `outputs/metrics/cnn_metrics.json`: final train, validation and test results, per-class accuracy, confusion matrix
- `outputs/plots/`:
  - `cnn_loss_curves.png`, `cnn_accuracy_curves.png`
  - `cnn_confusion_matrix.png`
  - `cnn_filters_untrained.png`, `cnn_filters_trained.png`
  - `cnn_feature_input.png`, `cnn_feature_maps_conv1.png`, `cnn_feature_maps_conv2.png`
  - `loss_mlp_vs_cnn.png`, `bars_mlp_vs_cnn.png`, `per_class_mlp_vs_cnn.png`

### Checkpoints

`.pt` files are not in Git (see `.gitignore`). They are shared through the group's Google Drive. Put `best_cnn.pt` in `outputs/checkpoints/` to use the official run; without it the notebook retrains the CNN.
