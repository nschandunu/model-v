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

## Exercise 1: MLP

The notebook trains a multilayer perceptron with three trainable layers (3072 → 512 → 256 → 10, ReLU, 1,707,274 parameters) on CIFAR-10. It plots the training and validation loss and accuracy, then reports the final train, validation and test accuracy with a confusion matrix and per-class accuracy.

### How to run

1. Open `notebooks/Exercise1_MLP.ipynb` from the `notebooks/` folder.
2. Run **Kernel → Restart & Run All**.

By default the notebook loads the group's official run (`outputs/checkpoints/best_mlp.pt` and `outputs/metrics/history.json`) and does not retrain. If the checkpoint is missing, or `RUN_TRAINING` is set to `True`, the MLP is trained from scratch and the checkpoint and history are overwritten.

### Expected runtime

Loading the official run takes under a minute. Training from scratch took 501 s, about **8.3 minutes on a CPU** (20 epochs), according to `train_time_s` in `outputs/metrics/history.json`.

### Data split

45,000 training / 5,000 validation / 10,000 test images, split with seed 42. Exercises 2 to 4 use the same split.

### Files

Outputs:

- `outputs/checkpoints/best_mlp.pt`: best-epoch weights (lowest validation loss, epoch 5)
- `outputs/metrics/history.json`: per-epoch loss and accuracy, best epoch, training time, settings
- `outputs/metrics/metrics.json`: final train, validation and test results, per-class accuracy, confusion matrix
- `outputs/plots/`:
  - `sample_images.png`
  - `loss_curves.png`, `accuracy_curves.png`
  - `confusion_matrix.png`, `per_class_accuracy.png`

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

## Exercise 3: Regularisation

The notebook compares the Exercise 2 CNN (baseline) with three versions that use dropout (p = 0.5), light data augmentation (random crop with 4-pixel padding and horizontal flip), and both together. All four were trained on the same machine with the same split and settings, and each final model was evaluated on the test set once.

| Run | Train acc (%) | Test acc (%) | Train-test gap |
|---|---|---|---|
| Baseline | 80.74 | 70.49 | 10.25 |
| Dropout p = 0.5 | 83.22 | 74.85 | 8.37 |
| Light augmentation | 76.18 | 74.38 | 1.80 |
| Combined | 73.94 | 72.85 | 1.09 |

### How to run

1. Open `notebooks/Exercise3_Regularisation.ipynb` from the `notebooks/` folder.
2. Run **Kernel → Restart & Run All**.

This notebook only reads saved results: it does not train, load checkpoints or download data, so it runs in a few seconds. It imports `src/ex3_plots.py`, so keep the `src/` folder next to `notebooks/`.

The training, evaluation and figure code is in `notebooks/scratch/C_ex3_runs.ipynb`, `C_ex3_eval.ipynb` and `C_ex3_figures.ipynb`. Earlier trials by Members A and B are in `A_ex3.ipynb` and `B_ex3.ipynb`.

### Files

Code:

- `src/experiments.py`: shared runner (`run_experiment`, `evaluate_final`) used for every Exercise 3 run
- `src/augment.py`: the light and full augmentation pipelines
- `src/model.py`: `CNN` and `CNNDropout`
- `src/ex3_plots.py`: loads the results and checks them against the saved metrics

Outputs:

- `outputs/metrics/ex3/`:
  - `final_runs.json`: which run is used for each technique
  - `history_*.json`: per-epoch history for every run, including the trial runs (`dropout_p025`, `aug_full`, `aug_light`)
  - `metrics_*.json`: final train, validation and test results for the four final runs
  - `summary.json`, `results_table.csv`, `results_table.md`
- `outputs/plots/ex3/`: `aug_samples.png` and `ex3_fig1` to `ex3_fig6`
- `outputs/checkpoints/ex3_*.pt`: weights for every run

`aug_light_rerun` is the light augmentation run retrained on the same machine as the other three, so hardware differences do not affect the comparison.
