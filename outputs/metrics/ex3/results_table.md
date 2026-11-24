| Model | Run | Train % | Val % | Test % | Gap (pp) | Test vs baseline | Test loss | Best epoch | s/epoch | Params |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | `baseline` | 80.74 | 71.84 | 70.49 | 10.25 | — | 0.869 | 7/20 | 17 | 60,362 |
| Dropout | `dropout_p050` | 83.22 | 74.70 | 74.85 | 8.37 | +4.36 | 0.735 | 19/20 | 20 | 60,362 |
| Augmentation | `aug_light_rerun` | 76.18 | 74.10 | 74.38 | 1.80 | +3.89 | 0.746 | 20/20 | 20 | 60,362 |
| Dropout + aug | `combined` | 73.94 | 72.48 | 72.85 | 1.09 | +2.36 | 0.788 | 18/20 | 22 | 60,362 |
