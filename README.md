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
