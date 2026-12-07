# Model-V: CIFAR-10 Set Exercises

**PUSL3123 AI and Machine Learning · Assessment 1 (Set Exercises) · University of Plymouth**

Group **Model-V**: Senuka Chandunu, Oshada Rashmika, Asila Ranasinghe, Vihangi Yapa
Module leader: Dr Vivek Singh · Repository: <https://github.com/nschandunu/model-v>

This repository holds everything we built for Assessment 1: four PyTorch experiments on CIFAR-10 (an MLP, a CNN, regularisation of that CNN, and a width/depth study), the shared code behind them, every result file and figure, the tests and CI, and the full history of how the four of us got there. One notebook per exercise sits in `notebooks/`, and each one runs top to bottom with **Kernel → Restart & Run All**.

---

## Results at a glance

| Exercise | Model | Parameters | Train acc | Val acc | Test acc | Main finding |
|---|---|---|---|---|---|---|
| 1 | MLP, 3 linear layers | 1,707,274 | 63.69% | 50.92% | **52.14%** | Overfits after epoch 5; flattening throws away spatial structure |
| 2 | CNN, 2 conv + 1 linear | 60,362 | 79.46% | 70.64% | **71.07%** | +18.9 points with 28× fewer parameters |
| 3 | CNN + dropout (p = 0.5) | 60,362 | 83.22% | 74.70% | **74.85%** | Best test accuracy; delays overfitting (best epoch 7 → 19) |
| 3 | CNN + light augmentation | 60,362 | 76.18% | 74.10% | **74.38%** | Train–test gap 10.25 → 1.80 points |
| 3 | CNN + both | 60,362 | 73.94% | 72.48% | **72.85%** | Smallest gap, but under-fits in 20 epochs |
| 4 | 3 conv layers (32→64→128) | 113,738 | – | **74.72%** | – | Depth beats width, and is cheaper |

Exercise 4 is a design study, so it reports validation accuracy only and never touches the test set. Exercise 3 numbers come from one machine, where the baseline CNN scored 70.49% on test.

![Final accuracy across the exercises](docs/images/cross_exercise.png)

---

## Contents

1. [The team and how the work was split](#1-the-team-and-how-the-work-was-split)
2. [Project timeline](#2-project-timeline)
3. [How we worked: branches, pull requests, review and CI](#3-how-we-worked-branches-pull-requests-review-and-ci)
4. [Getting started](#4-getting-started)
5. [Repository layout](#5-repository-layout)
6. [Common experimental protocol](#6-common-experimental-protocol)
7. [Exercise 1: MLP](#7-exercise-1-mlp)
8. [Exercise 2: CNN](#8-exercise-2-cnn)
9. [Exercise 3: Regularisation](#9-exercise-3-regularisation)
10. [Exercise 4: Width and depth](#10-exercise-4-width-and-depth)
11. [Comparison across the exercises](#11-comparison-across-the-exercises)
12. [Reproducibility: the problems we hit and how we fixed them](#12-reproducibility-the-problems-we-hit-and-how-we-fixed-them)
13. [Tests and CI](#13-tests-and-ci)
14. [Every pull request](#14-every-pull-request)
15. [Submission, report and AI declaration](#15-submission-report-and-ai-declaration)
16. [References](#16-references)

---

## 1. The team and how the work was split

Every exercise was divided into four roles, **A to D**, with roughly equal estimated workload. The roles **rotated** between exercises, so each of us built data, model, training, evaluation and analysis code at some point, and every exercise had a different person integrating the final notebook. Each role had a written guide listing its deliverables, what it handed to whom, and who reviewed it. All four members contributed equally.

| Member | Exercise 1 (MLP) | Exercise 2 (CNN) | Exercise 3 (Regularisation) | Exercise 4 (Width and depth) |
|---|---|---|---|---|
| **Senuka Chandunu** | **D**: evaluation and integration, final notebook, single test evaluation | **D**: CNN test evaluation, MLP vs CNN comparison, final notebook, reproducibility check | **C**: shared experiment runner, final training runs, single test evaluation, `summary.json` | **D**: plotting module and tests, same-machine re-runs, final notebook |
| **Oshada Rashmika** | **B**: three-layer MLP; repository, PR template and CI set-up | **B**: filter and feature-map visualisation module | **D**: Exercise 3 plotting module with tests, Exercise 3 notebook, CI update | **A**: width runs (16→32, 64→128) |
| **Asila Ranasinghe** | **C**: training loop, seed/device helpers, official MLP run | **C**: official CNN run, MLP vs CNN plots, README section and `requirements.txt` | **A**: shared data loaders, `CNNDropout` and its tests | **B**: `CNNFlex` model, depth runs (1 and 3 conv layers), depth analysis |
| **Vihangi Yapa** | **A**: CIFAR-10 data pipeline and seeded 45k/5k split | **A**: `CNN` class with six tests | **B**: data augmentation module, tests and selection runs | **C**: runner tag argument, base run, `summary.json`, training-curves plot |

### What each of us did

**Senuka Chandunu.** *Ex 1:* assembled the self-contained `Exercise1_MLP` notebook, checked the checkpoint against the training history and ran the single test evaluation (metrics, confusion matrix, figures). *Ex 2:* evaluated the CNN on the test set once, built the MLP vs CNN comparison table and per-class analysis, generated the filter, feature-map and comparison figures with Oshada's and Asila's code, measured how far each layer moved from its initial weights, and ran a fresh-clone reproducibility check. *Ex 3:* wrote the shared experiment runner `src/experiments.py` with a guard that blocks a second test evaluation, trained all final models on one machine, ran the single test evaluation and made the Exercise 3 figures. *Ex 4:* wrote `src/ex4_plots.py` with tests, retrained all five width/depth models on one machine, added the multiply-adds measure and built the final `Exercise4_WidthDepth` notebook. As repository owner, merged most pull requests, wrote the README sections for Exercises 1, 3 and 4, and compiled the report.

**Oshada Rashmika.** Set up the repository: folder structure, README, pull-request template and the GitHub Actions workflow that runs ruff and pytest on every pull request (later updated for Exercise 3). *Ex 1:* implemented and verified the three-layer MLP and its parameter count. *Ex 2:* wrote the filter and feature-map visualisation module using forward hooks, with tests. *Ex 3:* wrote `src/ex3_plots.py` with tests and the `Exercise3_Regularisation` notebook. *Ex 4:* trained the narrow and wide models (16→32, 64→128) with guards against overwriting results.

**Asila Ranasinghe.** *Ex 1:* wrote the training and validation loops (`train_model`, `evaluate_epoch`), the seed and device helpers with fake-data tests, and trained the official MLP. *Ex 2:* trained the official CNN with the MLP settings, timed it, wrote the MLP vs CNN comparison plots, and added the README Exercise 2 section and `requirements.txt`. *Ex 3:* wrote the shared data loaders `src/data.py`, which reproduce the Exercise 1 split exactly, and the `CNNDropout` model with five tests. *Ex 4:* wrote `CNNFlex`, the flexible model behind every width and depth variation, trained the one- and three-layer CNNs and analysed where the parameters sit.

**Vihangi Yapa.** *Ex 1:* built the CIFAR-10 data pipeline: loading, normalisation, the seeded 45,000/5,000 split and the data loaders. *Ex 2:* implemented the `CNN` class with six tests (layer count, shapes, gradients, memorising a small batch). *Ex 3:* wrote the training-only augmentation module (light and full) with tests, trained both versions and chose light augmentation on validation data. *Ex 4:* added the tag argument to the runner, trained the base model, built `summary.json` with automatic checks, and wrote the training-curves plot and complexity table.

### Project overview

![Mind map of the project](docs/images/diagram_mindmap.png)

### Commits by member

![Commits per member and exercise](docs/images/team_commits.png)

On `dev` there are **193 commits** (merges excluded) and **23 merged pull requests**: Senuka 59, Vihangi 62, Asila 54, Oshada 18. Commit counts reflect commit style and role, not effort: repository set-up and notebook-wide work tend to land as a few large commits, while module work with tests lands as many small ones. The chart covers the exercise work up to 2 December.

---

## 2. Project timeline

From the first commit on **8 November 2026** to the last pull request on **3 December 2026**: 26 days, four exercises, one repository.

```mermaid
gantt
    title Model-V project timeline (2026)
    dateFormat YYYY-MM-DD
    axisFormat %d %b
    section Set-up
    Repository, PR template, CI (#1)        :done, s1, 2026-11-08, 2d
    section Exercise 1 (MLP)
    Data pipeline (#3)                       :done, e11, 2026-11-09, 2d
    MLP model (#4)                           :done, e12, 2026-11-10, 2d
    Training loop + official run (#5)        :done, e13, 2026-11-11, 2d
    Final notebook + test evaluation (#6)    :done, e14, 2026-11-13, 5d
    section Exercise 2 (CNN)
    CNN model + tests (#7)                   :done, e21, 2026-11-19, 3d
    Visualisation + CNN run (#8, #9)         :done, e22, 2026-11-21, 2d
    Final notebook, README (#10, #11)        :done, e23, 2026-11-22, 2d
    section Exercise 3 (Regularisation)
    Loaders + CNNDropout (#12)               :done, e31, 2026-11-23, 1d
    Augmentation + runs (#13)                :done, e32, 2026-11-23, 2d
    Runner, final runs, test eval (#14)      :done, e33, 2026-11-23, 2d
    Plots + notebook (#15)                   :done, e34, 2026-11-25, 3d
    section Exercise 4 (Width and depth)
    Runner tag, CNNFlex, base run (#16–#18)  :done, e41, 2026-11-26, 2d
    Depth, curves, width runs (#19–#21)      :done, e42, 2026-11-28, 2d
    All runs in summary (#22)                :done, e43, 2026-11-29, 4d
    Same-machine runs + notebook (#23)       :done, e44, 2026-12-01, 2d
    section Wrap-up
    README for every exercise (#24)          :done, w1, 2026-12-03, 1d
    Report, fresh-clone checks, ZIP          :done, w2, 2026-12-03, 4d
    Submission deadline                      :milestone, m1, 2026-12-07, 0d
```

### Merged pull requests by date

![The merged pull requests by date and owner](docs/images/team_pr_timeline.png)

### The story, phase by phase

**Set-up (8 November).** Oshada created the repository structure with a README in each folder, a pull-request template and a GitHub Actions workflow that runs `ruff` and `pytest`. From then on, nothing reached `dev` without a pull request.

**Exercise 1: the MLP baseline (9–17 November).** Vihangi built the data pipeline and the seeded split, Oshada the three-layer MLP, Asila the training loop and the official run, and Senuka the evaluation and the final notebook. We tagged the finished exercise `v1.0-ex1`. The MLP reached 52.14% on test and overfitted after epoch 5, which set up everything that followed.

**Exercise 2: the CNN (19–23 November).** Same split, same optimiser, same epochs, read straight from the Exercise 1 run so the settings could not drift. Vihangi wrote the CNN with six tests, Oshada the filter and feature-map visualisation, Asila the official run and the comparison plots, and Senuka the test evaluation, the comparison and the notebook. Test accuracy jumped to 71.07% with 28 times fewer parameters.

**Exercise 3: regularisation (23–27 November).** Asila wrote shared data loaders and `CNNDropout`, Vihangi the augmentation module, Senuka a shared runner with a one-shot test guard, and Oshada the plotting module and the notebook. Partway through we found that the same code and seed gave results about 1.2 points apart on different laptops, so all four final models were retrained on one machine before anything was compared (see [section 12](#12-reproducibility-the-problems-we-hit-and-how-we-fixed-them)).

**Exercise 4: width and depth (26 November – 2 December).** Asila built `CNNFlex`, Vihangi added a tag argument to the runner and built `summary.json`, Oshada trained the width models, Asila the depth models, and Senuka the plots and the final notebook. The first runs were spread over three laptops and seemed to show width helping steadily. Retraining all five on one machine showed that was mostly hardware noise: width levels off, depth keeps helping.

**Wrap-up (3–7 December).** README sections for every exercise (#24), a fresh-clone run of every notebook, the written report and the submission ZIP.

---

## 3. How we worked: branches, pull requests, review and CI

![Our GitHub workflow](docs/images/diagram_workflow.png)

- **Branches.** `main` is the release branch; all development happened on `dev`. Every task got its own branch: `feat/` for code, `exp/` for experiment runs, `docs/` for documentation, `chore/` for set-up, usually with the member letter in the name (for example `feat/a-data-pipeline`, `exp/c-final-eval`, `feat/d-ex4-notebook`).
- **Small commits.** Work was committed in small steps with conventional prefixes (`feat`, `fix`, `test`, `docs`, `analysis`, `exp`, `chore`), and scratch notebooks in `notebooks/scratch/` kept each member's checks.
- **Pull requests.** Every branch was merged into `dev` through a pull request using the team template: what it does, why it was needed, what changed, how it was tested (with a checklist) and the results.
- **Review.** Each role guide named a review partner, who read the pull request before it was merged.
- **CI.** GitHub Actions ran syntax checks, `ruff check .` and `pytest` on every push and pull request to `dev` and `main`. A failing check meant fixing and pushing again.
- **Large files.** CIFAR-10 and the model checkpoints (`.pt`) are not stored in Git. Checkpoints were shared through the group's Google Drive and are included in the submission ZIP.

---

## 4. Getting started

### Install

The code was written for Python 3.11. From the repo root:

```
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS / Linux
pip install -r requirements.txt
```

`requirements.txt` pins torch 2.15, torchvision 0.29, numpy, matplotlib, scikit-learn and Jupyter.

### Data

CIFAR-10 (about 170 MB) is downloaded automatically into `data/raw/` the first time a notebook needs it. If the download is blocked on your network, download `cifar-10-python.tar.gz` yourself and put it (or the extracted `cifar-10-batches-py/` folder) in `data/raw/`.

### Run

Open a notebook **from the `notebooks/` folder** (the relative paths depend on it) and run **Kernel → Restart & Run All**.

| Notebook | What it needs | Default behaviour | Time to run | Time to retrain |
|---|---|---|---|---|
| `Exercise1_MLP.ipynb` | data, `best_mlp.pt` | loads the official run, evaluates once | under a minute | 8.3 min on CPU |
| `Exercise2_CNN.ipynb` | data, `best_cnn.pt`, Ex 1 results | loads the official run, evaluates once | about a minute | 19.3 min on CPU |
| `Exercise3_Regularisation.ipynb` | `src/`, `outputs/metrics/ex3/` | reads saved results only | seconds | see the scratch notebooks |
| `Exercise4_WidthDepth.ipynb` | data, `outputs/metrics/ex4_same/` | loads the five saved runs | under a minute | about 43 min on CPU |

Exercises 1, 2 and 4 retrain from scratch if `RUN_TRAINING = True` or if the checkpoint or history is missing. Retraining on another machine gives slightly different numbers (see [section 12](#12-reproducibility-the-problems-we-hit-and-how-we-fixed-them)).

Every notebook was checked from a fresh clone before submission: with the checkpoints all four ran with no errors and reproduced the saved metrics files exactly; without them, Exercises 3 and 4 still ran and Exercises 1 and 2 retrained as expected.

---

## 5. Repository layout

```
model-v/
├── README.md                 this file
├── requirements.txt          pinned packages (Python 3.11)
├── .github/
│   ├── PULL_REQUEST_TEMPLATE.md
│   └── workflows/ci.yml      ruff + pytest on every push and PR
├── data/
│   ├── raw/                  CIFAR-10 downloads here (not in Git)
│   └── processed/
├── docs/images/              figures and screenshots used in this README
├── notebooks/
│   ├── Exercise1_MLP.ipynb
│   ├── Exercise2_CNN.ipynb
│   ├── Exercise3_Regularisation.ipynb
│   ├── Exercise4_WidthDepth.ipynb
│   ├── 01_cifar10_data_pipeline.ipynb, B_model.ipynb, C_train.ipynb   Exercise 1 working notebooks
│   └── scratch/              each member's working notebooks (A_, B_, C_, D_ prefixes)
├── src/
│   ├── data.py               shared CIFAR-10 loaders, seeded 45k/5k split
│   ├── model.py              MLP, CNN, CNNDropout, CNNFlex, parameter counting
│   ├── augment.py            light and full training augmentation
│   ├── training/train.py     training and validation loops
│   ├── utils/helpers.py      seed and device helpers
│   ├── experiments.py        shared runner (run_experiment, evaluate_final with a one-shot test guard)
│   ├── visualise.py          filter and feature-map plots
│   ├── compare_plots.py      MLP vs CNN plots, training curves
│   ├── ex3_plots.py          Exercise 3 loading and checks
│   └── ex4_plots.py          Exercise 4 width, depth, size and compute plots
├── outputs/
│   ├── checkpoints/          trained weights (.pt, not in Git; in the submission ZIP)
│   ├── metrics/              histories and final results as JSON (ex3/, ex4/, ex4_same/)
│   └── plots/                every figure (ex3/, ex4/)
└── tests/                    unit tests for the plotting helpers
```

---

## 6. Common experimental protocol

Every exercise uses the same protocol so that each comparison changes one thing at a time.

- **Data split.** The 50,000 CIFAR-10 training images are split once with seed 42 into **45,000 training** and **5,000 validation** images. The **10,000 test images** are never used for training, tuning or model selection.
- **Pre-processing.** Per-channel normalisation with the CIFAR-10 mean and standard deviation. No augmentation unless stated (Exercise 3).
- **Training.** Cross-entropy loss, Adam with learning rate 0.001, batch size 128, 20 epochs, seed 42.
- **Model selection.** The checkpoint with the lowest validation loss is kept (early stopping by checkpoint).
- **Testing.** Each final model is evaluated on the test set **once**. Exercise 4 reports validation results only.
- **One machine.** All final models of Exercises 3 and 4 were trained on the same computer (see [section 12](#12-reproducibility-the-problems-we-hit-and-how-we-fixed-them)).

![The architectures used in Exercises 1 to 4](docs/images/diagram_arch.png)

---

## 7. Exercise 1: MLP

**Goal:** a multilayer perceptron with three trainable layers as the baseline.

**Model.** Each 32×32×3 image is flattened into 3,072 values and passed through `Linear(3072→512) → ReLU → Linear(512→256) → ReLU → Linear(256→10)`. That is **1,707,274 parameters**, 92% of them in the first layer. The output layer returns raw logits because cross-entropy applies log-softmax itself.

![Sample CIFAR-10 training images](outputs/plots/sample_images.png)

### Results (best epoch 5 of 20)

| Split | Accuracy | Loss |
|---|---|---|
| Train (45,000) | 63.69% | 1.026 |
| Validation (5,000) | 50.92% | 1.418 |
| Test (10,000) | **52.14%** | 1.399 |

Train–test gap: 11.55 points. Training took 501 s on CPU.

<p align="center">
  <img src="outputs/plots/loss_curves.png" width="49%" alt="MLP loss curves">
  <img src="outputs/plots/accuracy_curves.png" width="49%" alt="MLP accuracy curves">
</p>

Validation loss bottomed out at epoch 5 and then rose to 2.368 by epoch 20 while training loss kept falling: after epoch 5 the network memorised the training images. Keeping the epoch-5 weights was essential.

<p align="center">
  <img src="outputs/plots/confusion_matrix.png" width="49%" alt="MLP confusion matrix">
  <img src="outputs/plots/per_class_accuracy.png" width="49%" alt="MLP per-class accuracy">
</p>

Ship (72.6%), automobile (67.5%) and airplane (60.4%) were easiest, helped by distinctive backgrounds such as sea and sky. Dog (35.0%) and cat (36.3%) were hardest; the most common mistake was a dog predicted as a cat (271 of 1,000 dogs).

**Why it stops here.** Flattening throws away which pixels are neighbours, so the MLP relies on global colour patterns rather than local shapes, and a shifted object looks completely different to it. With 1.7 million parameters it memorises easily. Convolution fixes both problems.

### From the notebook

![Exercise 1: the MLP and its parameter count](docs/images/nb_ex1_model.png)
![Exercise 1: final evaluation](docs/images/nb_ex1_test.png)
![Exercise 1: summary](docs/images/nb_ex1_summary.png)

### Files

- `outputs/checkpoints/best_mlp.pt`: best-epoch weights
- `outputs/metrics/history.json`: per-epoch loss and accuracy, best epoch, training time, settings
- `outputs/metrics/metrics.json`: final results, per-class accuracy, confusion matrix
- `outputs/plots/`: `sample_images.png`, `loss_curves.png`, `accuracy_curves.png`, `confusion_matrix.png`, `per_class_accuracy.png`

---

## 8. Exercise 2: CNN

**Goal:** replace the MLP with a CNN that also has three trainable layers, train it under identical conditions and compare.

**Model.** `Conv 3×3 (32) → ReLU → MaxPool → Conv 3×3 (64) → ReLU → MaxPool → Flatten (4,096) → Linear(4096→10)`, with padding 1 so only pooling shrinks the image (32 → 16 → 8). That is **60,362 parameters**, 28 times fewer than the MLP. The training settings are read directly from the Exercise 1 run, and the CNN was deliberately not tuned separately, so the comparison isolates the architecture.

### MLP and CNN compared

| Metric | MLP (Ex 1) | CNN (Ex 2) |
|---|---|---|
| Trainable layers | 3 Linear | 2 Conv2d + 1 Linear |
| Trainable parameters | 1,707,274 | 60,362 |
| Train / validation / test accuracy | 63.69 / 50.92 / 52.14% | 79.46 / 70.64 / **71.07%** |
| Test loss | 1.399 | 0.856 |
| Train–test gap | 11.55 points | 8.39 points |
| Best epoch; best validation loss | 5; 1.418 | 6; 0.847 |
| Validation loss at epoch 20 | 2.368 (+67%) | 1.123 (+33%) |
| Multiply-adds per image; time per epoch (CPU) | 1.7 M; 25 s | 5.6 M; 58 s |

<p align="center">
  <img src="outputs/plots/loss_mlp_vs_cnn.png" width="49%" alt="Loss curves, MLP vs CNN">
  <img src="outputs/plots/per_class_mlp_vs_cnn.png" width="49%" alt="Per-class accuracy, MLP vs CNN">
</p>

![Test accuracy and model size, MLP vs CNN](outputs/plots/bars_mlp_vs_cnn.png)

The CNN is better on every split, and its smaller train–test gap means the gain is better generalisation, not memorisation. Every class improved; shape-defined classes gained most (dog +30.9, truck +29.9, horse +24.6), while ship and automobile, which the MLP already recognised by colour and background, gained least. The CNN is slower per epoch despite having fewer parameters, because each filter is applied at every position.

<p align="center">
  <img src="outputs/plots/cnn_loss_curves.png" width="49%" alt="CNN loss curves">
  <img src="outputs/plots/cnn_accuracy_curves.png" width="49%" alt="CNN accuracy curves">
</p>

![CNN confusion matrix](outputs/plots/cnn_confusion_matrix.png)

### What the convolutions learned

<p align="center">
  <img src="outputs/plots/cnn_filters_untrained.png" width="49%" alt="conv1 filters before training">
  <img src="outputs/plots/cnn_filters_trained.png" width="49%" alt="conv1 filters after training">
</p>

<p align="center">
  <img src="outputs/plots/cnn_feature_input.png" width="20%" alt="Input image">
  <img src="outputs/plots/cnn_feature_maps_conv1.png" width="38%" alt="conv1 feature maps">
  <img src="outputs/plots/cnn_feature_maps_conv2.png" width="38%" alt="conv2 feature maps">
</p>

Local receptive fields let each unit learn edges and textures, weight sharing finds a pattern anywhere with few parameters, and pooling with depth builds larger parts from smaller ones. The conv1 maps trace the horse's edges; conv2 units each cover an 8×8-pixel region and respond to larger parts. The trained conv1 filters stayed close to their random start (similarity 0.93), while conv2 (0.61) and the final layer (0.17) changed far more.

### From the notebook

![Exercise 2: the CNN and its parameter count](docs/images/nb_ex2_model.png)
![Exercise 2: final evaluation](docs/images/nb_ex2_test.png)
![Exercise 2: MLP vs CNN comparison table](docs/images/nb_ex2_compare.png)
![Exercise 2: how far each layer moved from its initial weights](docs/images/nb_ex2_layers.png)

### Files

- `outputs/checkpoints/best_cnn.pt`
- `outputs/metrics/cnn_history.json`, `outputs/metrics/cnn_metrics.json`
- `outputs/metrics/cnn_rerun_history.json`, `cnn_rerun_metrics.json`: the same-machine retrain used as the Exercise 3 reference
- `outputs/plots/cnn_*.png`, `loss_mlp_vs_cnn.png`, `bars_mlp_vs_cnn.png`, `per_class_mlp_vs_cnn.png`

---

## 9. Exercise 3: Regularisation

**Goal:** find out whether dropout and data augmentation help the Exercise 2 CNN generalise.

**Set-up.** The Exercise 2 CNN is the unchanged baseline. Every model went through one shared runner (`src/experiments.py`) with the common protocol and keeps 60,362 parameters, so differences come from regularisation alone. All four final models were trained on one machine, where the retrained baseline matched our same-machine Exercise 2 retrain exactly. The dropout rate and augmentation type were chosen on validation data only, and each final model was tested once.

- **Dropout** sits between the flattened features and the final linear layer, which holds 68% of the parameters. p = 0.5 beat p = 0.25 on validation (74.70% against 74.38%).
- **Light augmentation** shifts each training image by up to 4 pixels (random crop with padding 4) and flips it horizontally. It beat full augmentation, which adds ±10° rotations, on validation (73.76% against 73.26%). Vertical flips were left out because an upside-down ship is not realistic.

![Training images before and after augmentation](outputs/plots/ex3/aug_samples.png)

### Results

| Model | Train | Validation | Test | Gap (points) | Test vs baseline | Best epoch |
|---|---|---|---|---|---|---|
| Baseline CNN | 80.74% | 71.84% | 70.49% | 10.25 | – | 7/20 |
| Dropout (p = 0.5) | 83.22% | 74.70% | **74.85%** | 8.37 | +4.36 | 19/20 |
| Light augmentation | 76.18% | 74.10% | 74.38% | **1.80** | +3.89 | 20/20 |
| Dropout + augmentation | 73.94% | 72.48% | 72.85% | 1.09 | +2.36 | 18/20 |

Train accuracy is measured on plain training images in evaluation mode, because dropout and augmentation lower the accuracy logged during training.

<p align="center">
  <img src="outputs/plots/ex3/ex3_fig2_train_test_gap.png" width="49%" alt="Train and test accuracy with the gap">
  <img src="outputs/plots/ex3/ex3_fig1_val_loss_overlay.png" width="49%" alt="Validation loss per epoch">
</p>

![Training and validation accuracy per epoch](outputs/plots/ex3/ex3_fig4_accuracy_curves.png)

<p align="center">
  <img src="outputs/plots/ex3/ex3_fig3_test_vs_gap.png" width="49%" alt="Test accuracy against gap">
  <img src="outputs/plots/ex3/ex3_fig5_per_class_change.png" width="49%" alt="Per-class change against the baseline">
</p>

**How we judged it.** A technique improves generalisation if the train–test gap shrinks *and* test accuracy holds or rises. It has limited benefit if the gap shrinks only because training accuracy falls, or test accuracy moves by less than 0.5 points.

- **Augmentation** closes the gap most (10.25 → 1.80). Training accuracy falls because the network never sees the same image twice, yet test accuracy rises 3.89 points, so the smaller gap is real generalisation. Its best epoch is the last one: it was still improving.
- **Dropout** gives the best test accuracy (+4.36) but shrinks the gap only modestly. It mainly delays overfitting: the best epoch moves from 7 to 19.
- **Both together** give the smallest gap but lower test accuracy than either alone: the doubly regularised 60k-parameter network under-fits within 20 epochs.
- The 0.47-point difference between dropout and augmentation is smaller than the variation between machines, so the two cannot be ranked confidently. Their roughly 4-point lead over the baseline is well above that noise.

### From the notebook

![Exercise 3: comparison of the four final models](docs/images/nb_ex3_table.png)

### Files

- Code: `src/experiments.py`, `src/data.py`, `src/augment.py`, `src/model.py` (`CNNDropout`), `src/ex3_plots.py`
- Training, evaluation and figures: `notebooks/scratch/C_ex3_runs.ipynb`, `C_ex3_eval.ipynb`, `C_ex3_figures.ipynb`; earlier trials in `A_ex3.ipynb`, `B_ex3.ipynb`
- `outputs/metrics/ex3/`: `final_runs.json`, `history_*.json` for every run including trials, `metrics_*.json` for the four final runs, `summary.json`, `results_table.csv`, `results_table.md`
- `outputs/plots/ex3/`: `aug_samples.png`, `ex3_fig1` to `ex3_fig6`
- `outputs/checkpoints/ex3_*.pt`

---

## 10. Exercise 4: Width and depth

**Goal:** see how the number of filters per layer (width) and the number of conv layers (depth) affect accuracy and computational cost.

**Set-up.** `CNNFlex` builds one block (3×3 conv, ReLU, 2×2 max pooling) per entry in a list of filter counts, then one linear layer. The 32→64 model is the Exercise 2 CNN and belongs to both groups, so five runs give all six variations. Complexity is measured by parameters, multiply-adds per image (machine-independent) and time per epoch.

| Variation | Filters | Parameters | Multiply-adds / image | Best epoch | Val acc | Val-loss rise after best | s / epoch |
|---|---|---|---|---|---|---|---|
| Width 1 | 16→32 | 25,578 | 1.64 M | 10 | 68.62% | 0.040 | 13.1 |
| Width 2 = Depth 2 | 32→64 | 60,362 | 5.64 M | 7 | 71.84% | 0.292 | 23.9 |
| Width 3 | 64→128 | 157,578 | 20.73 M | 6 | 71.76% | 0.455 | 51.4 |
| Depth 1 | 32 | 82,826 | 0.97 M | 11 | 65.50% | 0.133 | 12.9 |
| Depth 3 | 32→64→128 | 113,738 | 10.34 M | 6 | **74.72%** | 0.627 | 27.4 |

![Validation accuracy and training loss by width](outputs/plots/ex4/fig_width.png)

**Width levels off.** Doubling from 16→32 to 32→64 added 3.2 points; doubling again added nothing (71.76%), although the widest model has 2.6× the parameters, 3.7× the multiply-adds and takes 2.2× as long per epoch. The extra capacity went into fitting the training set. With only two conv-and-pool blocks every feature still covers a 10×10-pixel patch, so more filters just add more detectors of the same local scale.

![Validation accuracy and training loss by depth](outputs/plots/ex4/fig_depth.png)

**Depth keeps helping.** 65.50% → 71.84% → 74.72% for one, two and three layers. The one-layer model has *more* parameters than the two-layer one yet is the least accurate: 99% of its weights sit in the final linear layer, which sees only 4×4-pixel patches. Each block widens the area a feature covers (4, 10, 22 pixels) and shrinks the final layer.

![Validation accuracy against parameters and multiply-adds](outputs/plots/ex4/fig_val_acc_vs_size_and_compute.png)

**How the parameters are arranged matters more than how many there are.** The deepest model is the most accurate with fewer parameters than the widest, and it is cheaper: 74.72% at 10.3 M multiply-adds and 27.4 s per epoch, against 71.76% at 20.7 M and 51.4 s.

![Validation-loss rise after the best epoch](outputs/plots/ex4/fig_overfitting.png)

**Bigger models learn faster and overfit sooner.** The best epoch moves from 10–11 down to 6, and validation loss rises afterwards by up to 0.455 (width) and 0.627 (depth). The smallest models barely overfit but under-fit instead. The train–validation gap at epoch 20 is 9.79 points for the narrowest model against 22.06 for the widest and 22.63 for the deepest.

![Training and validation loss by width](outputs/plots/ex4/fig_curves_width.png)
![Training and validation loss by depth](outputs/plots/ex4/fig_curves_depth.png)

### Three machines against one

| Run | Team runs (three laptops) | One machine | Difference |
|---|---|---|---|
| 16→32 | 69.16% | 68.62% | −0.54 |
| 32→64 | 70.52% | 71.84% | +1.32 |
| 64→128 | 71.84% | 71.76% | −0.08 |
| 32 | 65.50% | 65.50% | 0.00 |
| 32→64→128 | 75.48% | 74.72% | −0.76 |

On the mixed-machine runs, width looked like a steady climb (69.16 → 70.52 → 71.84). On one machine the base model moved up by 1.32 points and the climb flattened out. This is why the final analysis uses only the one-machine runs.

### From the notebook

![Exercise 4: parameters, multiply-adds and receptive field](docs/images/nb_ex4_complexity.png)
![Exercise 4: loading the five same-machine runs](docs/images/nb_ex4_runs.png)
![Exercise 4: results for all six variations](docs/images/nb_ex4_summary.png)
![Exercise 4: team runs against one machine](docs/images/nb_ex4_machines.png)

### Files

- Code: `src/model.py` (`CNNFlex`), `src/ex4_plots.py`, `src/experiments.py` (tag argument)
- Runs: `notebooks/scratch/D_ex4_runs.ipynb` (same machine); `A_ex4.ipynb`, `B_ex4.ipynb`, `C_ex4.ipynb` (first runs)
- `outputs/metrics/ex4_same/`: histories and `summary.json` for the five one-machine runs used in the report
- `outputs/metrics/ex4/`: the team's first runs on three machines
- `outputs/plots/ex4/fig_*.png` (files without the `fig_` prefix are from the first runs)
- `outputs/checkpoints/ex4_same_*.pt`

---

## 11. Comparison across the exercises

- **Inductive bias beat parameter count.** Swapping the 1.7-million-parameter MLP for a 60,362-parameter CNN raised test accuracy from 52.14% to 71.07%, the largest single gain in the project.
- **Regularisation added about four points for free.** Dropout and augmentation each lifted test accuracy by roughly four points without a single extra parameter, at 17–22 s per epoch.
- **Depth, not width.** A third conv layer added a similar amount on validation; extra filters did not.
- **Overfitting followed every increase in capacity.** In every exercise the larger or less constrained models fitted the training set faster and overfitted sooner, so keeping the lowest-validation-loss checkpoint mattered throughout.

---

## 12. Reproducibility: the problems we hit and how we fixed them

| Problem | What we saw | What we did |
|---|---|---|
| **Hardware noise** | The same code, data and seed gave validation accuracy up to 1.3 points apart on different laptops. | All final models of Exercises 3 and 4 were retrained on one machine. There, the Exercise 3 baseline reproduced our same-machine Exercise 2 retrain bit for bit, and the Exercise 4 base model reproduced the Exercise 3 baseline exactly. |
| **A misleading width trend** | Mixed-machine runs suggested width helped steadily. | The one-machine re-run showed width levels off; the report and notebook use only the one-machine runs and explain the difference. |
| **Touching the test set twice** | Easy to do by accident when re-running cells. | `evaluate_final` in `src/experiments.py` refuses a second test evaluation of the same model unless overwriting is explicitly requested. |
| **Wrong checkpoint or stale results** | A notebook could load weights or results that do not match the reported run. | The Exercise 1 and 2 notebooks re-score the loaded checkpoint on validation and check it against the recorded best epoch before testing; the Exercise 3 and 4 notebooks check the saved results against the training histories before using them. |
| **Settings drifting between exercises** | Hand-copied hyper-parameters can differ. | Exercises 2–4 read their settings straight from the Exercise 1 and 2 histories. |
| **Blocked dataset download** | The automatic CIFAR-10 download can be blocked on some networks. | The notebooks use a local copy in `data/raw/` if one is present, so the tarball can be placed there by hand. |
| **Will it run for the marker?** | Notebooks that only work on the author's laptop. | Before submission every notebook was run from a fresh clone, with and without checkpoints, and the regenerated metrics files were compared with the committed ones. |

Retraining on a different machine is expected to give slightly different numbers. A test run of Exercise 1 on another CPU picked epoch 4 instead of 5, and a fresh Exercise 2 retrain gave 70.49% overall but per-class accuracies up to 12 points apart, which is why only large per-class effects are interpreted.

---

## 13. Tests and CI

The plotting helpers have unit tests (19 in total, in `tests/`), and model and data code was tested in the members' scratch notebooks and modules (shapes, parameter counts, gradients, memorising a small batch, the split reproducing exactly).

```
pip install pytest ruff
ruff check .
python -m pytest tests -q
```

GitHub Actions (`.github/workflows/ci.yml`) runs a syntax check, `ruff check .` and `pytest` on every push and pull request to `dev` and `main`.

---

## 14. Every pull request

All merged into `dev` through the team template, each with a named review partner and checked by CI.

| PR | Date | Exercise | Owner | What it did |
|---|---|---|---|---|
| #1 | 8 Nov | Set-up | Oshada | CI quality workflow, PR template, folder structure |
| #3 | 10 Nov | Ex 1 | Vihangi | CIFAR-10 data pipeline and seeded split |
| #4 | 11 Nov | Ex 1 | Oshada | Three-layer MLP |
| #5 | 12 Nov | Ex 1 | Asila | Training loop and official MLP run |
| #6 | 17 Nov | Ex 1 | Senuka | Exercise 1 notebook and single test evaluation |
| #7 | 21 Nov | Ex 2 | Vihangi | CNN model with tests |
| #8 | 22 Nov | Ex 2 | Oshada | Filter and feature-map visualisation |
| #9 | 22 Nov | Ex 2 | Asila | Official CNN run and comparison plots |
| #10 | 23 Nov | Ex 2 | Senuka | Exercise 2 notebook and test evaluation |
| #11 | 23 Nov | Ex 2 | Asila | README Exercise 2 section and `requirements.txt` |
| #12 | 23 Nov | Ex 3 | Asila | Shared data loaders and `CNNDropout` |
| #13 | 24 Nov | Ex 3 | Vihangi | Data augmentation module and selection runs |
| #14 | 24 Nov | Ex 3 | Senuka | Shared runner, final runs, single test evaluation |
| #15 | 27 Nov | Ex 3 | Oshada | Exercise 3 plots, notebook and tests |
| #16 | 27 Nov | Ex 4 | Vihangi | Runner tag argument |
| #17 | 27 Nov | Ex 4 | Asila | `CNNFlex` and depth runs |
| #18 | 27 Nov | Ex 4 | Vihangi | Base run and `summary.json` |
| #19 | 28 Nov | Ex 4 | Asila | Depth analysis |
| #20 | 29 Nov | Ex 4 | Vihangi | Training curves and complexity table |
| #21 | 29 Nov | Ex 4 | Oshada | Width runs |
| #22 | 29 Nov | Ex 4 | Vihangi | All five runs in `summary.json` |
| #23 | 2 Dec | Ex 4 | Senuka | Plots, same-machine runs and final notebook |
| #24 | 3 Dec | Docs | Senuka | README sections for Exercises 1, 3 and 4 |

---

## 15. Submission, report and AI declaration

- **Code:** this repository is submitted as a ZIP containing the four exercise notebooks with their outputs, `src/`, `tests/`, `outputs/` (metrics, plots and checkpoints), `requirements.txt` and this README. CIFAR-10 is left out and downloads on first run.
- **Report:** the written experimental report (PDF, at most 3,000 words in the main body) is submitted alongside it. It opens with the Individual Contributions section and ends with references and the signed Generative AI declaration.
- **Generative AI:** Assessment 1 is classed as Assisted Work. AI assistance was used as permitted and is declared in Appendix A of the report, signed by each member.

---

## 16. References

- Goodfellow, I., Bengio, Y. and Courville, A. (2016) *Deep learning*. MIT Press.
- Kingma, D.P. and Ba, J. (2015) 'Adam: a method for stochastic optimization', *ICLR 2015*.
- Krizhevsky, A. (2009) *Learning multiple layers of features from tiny images*. Technical report, University of Toronto.
- LeCun, Y., Bottou, L., Bengio, Y. and Haffner, P. (1998) 'Gradient-based learning applied to document recognition', *Proceedings of the IEEE*, 86(11), pp. 2278–2324.
- Nair, V. and Hinton, G.E. (2010) 'Rectified linear units improve restricted Boltzmann machines', *ICML 2010*, pp. 807–814.
- Paszke, A. et al. (2019) 'PyTorch: an imperative style, high-performance deep learning library', *NeurIPS 32*, pp. 8024–8035.
- Prechelt, L. (1998) 'Early stopping – but when?', in *Neural networks: tricks of the trade*. Springer, pp. 55–69.
- Shorten, C. and Khoshgoftaar, T.M. (2019) 'A survey on image data augmentation for deep learning', *Journal of Big Data*, 6, article 60.
- Simonyan, K. and Zisserman, A. (2015) 'Very deep convolutional networks for large-scale image recognition', *ICLR 2015*.
- Srivastava, N. et al. (2014) 'Dropout: a simple way to prevent neural networks from overfitting', *JMLR*, 15(56), pp. 1929–1958.
- Zeiler, M.D. and Fergus, R. (2014) 'Visualizing and understanding convolutional networks', *ECCV 2014*, pp. 818–833.

---

*Group Model-V · PUSL3123 AI and Machine Learning · December 2026*
