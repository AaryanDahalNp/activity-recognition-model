# Activity-recognition generalization study

**Question:** how much does standard evaluation overstate activity-recognition accuracy for new
people and new phones, and how much of that gap can be recovered?

| Hypothesis | Experiment | Status |
|---|---|---|
| H1 leakage: random window splits score higher than subject-held-out splits | E1 (replication of known effect) | supported, modest (~4 pts) |
| H2 hidden spread: the worst person is far below the mean | E2 (from E1's P2 runs, no new training) | supported (worst person 0.65 vs mean 0.93) |
| H3 device shift: UCI HAR <-> MotionSense loses macro-F1 | E3 | supported, very large (~0.76-0.79 macro-F1 for the CNN) |
| H4 recovery: rotation augmentation recovers part of the H3 drop | E4a | supported in part (recovers ~23% and ~44% of the drop; still far below within-dataset) |

## Headline results (full runs; every number is in `results/tables.md`)

All intervals are 95% bootstrap CIs over **people**; differences are paired over the same people.
CNN = 3 seeds, logistic regression = 1 seed. Leave-one-subject-out was used (no k-fold fallback).

| | Result |
|---|---|
| **Headline 1** (E1, replication) | P1 minus P2 macro-F1: **+0.039** CNN (CI +0.020 to +0.064), +0.048 logistic regression (CI +0.029 to +0.071). Dropping overlapping windows removes none of it detectably (overlap effect +0.007, CI -0.002 to +0.018: *no difference detected*); the same-person effect is +0.032 (CI +0.009 to +0.061). |
| **E2** | CNN under P2: mean 0.926, SD across people 0.087, worst person (subject 14) **0.654**. Sitting/standing carry the largest confusions (about 0.15 each way). ECE 0.016 (P1) vs 0.017 (P2); mean confidence when wrong rises from 0.71 to 0.76. |
| **Headline 2** (E3, 5 classes) | Within-dataset P2 to cross-dataset P3 drop, CNN: **0.76** (UCI to MotionSense, CI 0.72 to 0.80) and **0.79** (MotionSense to UCI, CI 0.76 to 0.83). Logistic regression: 0.59 and 0.69. |
| **E4a** | Rotation augmentation improves CNN P3 macro-F1 by **+0.173** (CI 0.127 to 0.222) and **+0.346** (CI 0.313 to 0.380), i.e. about 23% and 44% of the E3 drop. Seed SD with augmentation is large (about 0.10). |

Things to say carefully (they are real features of these results, not bugs I found):
- The leakage effect is real but small on UCI HAR (about 4 points); overlap itself is not the main driver.
- Cross-dataset, the CNN (0.12-0.13) is *worse* than logistic regression on magnitude-heavy features (0.20-0.31); both are
  near chance on some classes. Axes are deliberately not aligned, so much of this drop is the axis/sign convention mismatch,
  and the augmentation result is consistent with that. The experiments do not separate phone model, placement and axis convention.
- Unaugmented test macro-F1 even *rises* as test windows are rotated (see `fig_rotation.png`): rotating partly scrambles
  an already-misaligned domain. Do not read that figure as "rotation helps unaugmented models" in general.
- Result files record `git_commit: "no-git"` because the repo was not under git when the runs were made.

## Reproduce

```bash
pip install -r requirements.txt
make test            # leakage + correctness tests (run these first)
make data            # downloads UCI HAR + MotionSense if missing, caches, sanity-checks
make e1 e3 e4        # experiments; each run is resumable (finished runs are skipped)
make figures         # rebuilds every figure + results/tables.md from results/*.json only
make all             # everything above
make e1 QUICK=1      # 1-seed, 4-epoch, 3-fold smoke run into results_quick/ (never report these)
```

Compute note: the CNN costs roughly 1-2 minutes per fold on CPU. Full leave-one-subject-out with 3 seeds is
the slow part (E1 ≈ 1-2 h, E3 ≈ 3 h). The spec's allowed fallback is grouped 10-fold CV: set
`split.p2_folds: 10` in `configs/base.yaml` **and say so in the report**.

## How the repo maps to the design

```
configs/base.yaml     frozen hyperparameters (the spec's values, never tuned per protocol)
configs/e1,e3,e4.yaml one config per experiment, merged over base.yaml
data/download.py      fetch scripts only; raw data is never committed
src/har/datasets.py   loaders -> ONE common format; label tables; cache + manifest
src/har/windows.py    windowing per recording (cannot cross a recording boundary)
src/har/splits.py     P1 / P2 / P3 (+ validation people drawn from training people only)
src/har/features.py   M1: 56 hand-crafted features per window
src/har/models.py     M0 majority, M1/M2 logistic regression, M3 1D CNN (~44k params)
src/har/augment.py    3D rotation (same matrix for acc and gyro triads)
src/har/train.py      fold loop; normalization fit on train only; early stopping; JSON per run
src/har/evaluate.py   macro-F1, ECE (15 bins), abstention, bootstrap + paired bootstrap
scripts/              run_e1/e3/e4.py, make_figures.py (E2 lives here), sanity_check.py
tests/                21 tests, written before any training
```

## Decisions and why (the reasoning to cite in an interview)

1. **One common data format `[N, 6, 128]`.** Both loaders return the same `HARData` object, so splits, models and
   metrics never branch on dataset. This also makes cross-dataset runs a plain "train on rows from A, test on rows
   from B" (`splits.p3_cross`).
2. **Raw signals, not the Kaggle features.** UCI HAR's `Inertial Signals` folder holds raw windows; the Kaggle copy
   only has 561 engineered features. We use total acceleration (g) and gyro (rad/s). Sanity check: mean |acc| on
   standing windows is 1.033 g.
3. **Recording IDs for UCI are reconstructed.** UCI does not publish them. Its windows are in time order with 50%
   overlap, so the second half of window *i* equals the first half of window *i+1*. A new recording starts where that
   chain breaks or the person/activity changes (a test verifies the chain). This makes the "drop every second window"
   control possible. It is an approximation of true recordings (it finds ~850 bouts).
4. **Group = dataset id × 1000 + subject.** Subject 3 of UCI and subject 3 of MotionSense are different people; a single
   unique key stops them being merged in any split.
5. **Windowing per recording.** MotionSense is windowed one recording at a time and the results stacked, so no window
   can span two recordings (tested with constant-valued recordings).
6. **Leakage controls.** Normalization statistics are fit on the training fold inside every fold (`fit_normalizer`);
   the scikit-learn scaler sits inside a `Pipeline`; validation people for early stopping come from training people only;
   tests assert each of these.
7. **Rotation happens in physical units, before normalization**, with the same rotation for acceleration and gyro
   (both are vectors in the phone frame). Magnitude is preserved (tested).
8. **Metrics respect the two sources of variation separately:** the 95% interval is a bootstrap over *people*; the
   seed spread is reported as a separate SD. Scores are averaged over seeds per person, never best-seed.
   Differences use a paired bootstrap over people; if the interval includes 0 the table prints
   "no difference detected".
9. **Per-run JSON** stores config, seed, git commit, folds, per-person metrics and predictions (label, prediction,
   confidence). Figures read only those files.
10. **Hyperparameters are the spec's fixed values.** I did not run any tuning sweep; do not claim "tuned on validation
    folds" unless you actually do that and record it.

## What is NOT included (stay honest on a resume)

- E4b (few-shot personalization), E5 (pretrained wearable model) and the optional GRU (M4) - stretch items.
- The 4-page PDF report and related-work reading: `report/figures/` holds the generated figures.
- Dataset facts in the spec were written "from memory"; confirm subjects/placements against each dataset's README
  before quoting them. MotionSense's folder layout in `load_motionsense` is the one I know (`A_DeviceMotion_data/<act>_<n>/sub_<k>.csv`);
  verify against your download. The MotionSense download and loader were checked on the real data (24 subjects, 21,539 windows, ~1.006 g on standing).
- E1 is a **replication** of a known effect; cite prior work in the report.

## Resume bullets (numbers from `results/tables.md`)

- Built a reproducible evaluation framework (PyTorch, scikit-learn) measuring how random window splits overstate
  smartphone activity-recognition accuracy; subject-held-out evaluation lowered CNN macro-F1 by **3.9 points** (95% CI
  2.0-6.4, paired bootstrap over 30 subjects) on UCI HAR, with the worst subject at 0.65 vs a 0.93 mean.
- Quantified the cross-device gap between UCI HAR and MotionSense (CNN macro-F1 fell by **0.76-0.79**), and tested rotation
  augmentation, which recovered **23-44%** of it (paired 95% CIs excluded zero).
- Wrote 21 leakage/correctness tests (subject disjointness, train-only normalization, recording-boundary windowing,
  rotation invariants) and a one-command pipeline that regenerates every figure from per-run JSON.
