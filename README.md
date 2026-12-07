# Activity recognition: how much does standard testing overstate accuracy?

Phone-sensor activity recognition is usually scored by randomly splitting windows into train and test.
This project measures how much that overstates performance for a **new person** and for a **new phone**, and
whether rotation augmentation wins some of it back. Datasets: UCI HAR (30 people, phone on the waist) and
MotionSense (24 people, iPhone in the trouser pocket). Models are small and fixed (no tuning):
M0 majority class, M1 logistic regression on 56 hand-made features, M2 logistic regression on UCI's 561 features,
M3 small 1D CNN.

## Results

Macro-F1, 95% CIs from resampling people. CNN = 3 seeds. All numbers are in `results/tables.md`.

| Experiment | Finding |
|---|---|
| **E1** leakage (replication of a known effect) | Random windows vs new person: **+0.039** CNN (CI 0.020 to 0.064), +0.048 logistic regression. Removing overlapping windows changes almost nothing (+0.007, CI -0.002 to 0.018: no difference detected), so the gain comes from seeing the same person. |
| **E2** who it fails on | CNN on new people: mean 0.926, worst person **0.654**. Sitting vs standing is the main confusion. ECE 0.016 (random) vs 0.017 (new person). |
| **E3** new phone (5 shared classes) | Within-dataset 0.89 to 0.92, cross-dataset 0.12 to 0.13: a drop of **0.76 / 0.79** (CIs 0.72 to 0.80 / 0.76 to 0.83). |
| **E4a** rotation augmentation | Cross-dataset CNN improves by **+0.17 / +0.35**, about 23% / 44% of the drop. Large seed variation (SD about 0.10). |

Caveats: two datasets and small models; phone model, body position and axis direction change together, so their
separate effects are not separated; models were not tuned; UCI recording ids are rebuilt from window overlap.
Cross-dataset the CNN does worse than logistic regression (axes are deliberately not aligned).

## Files

```
har.py               main code: loading, windowing, P1/P2/P3 splits, features, models,
                     rotation augmentation, training, metrics
run_experiments.py   python run_experiments.py check | e1 | e3 | e4   (add --quick for a tiny trial)
make_figures.py      rebuilds every figure and results/tables.md from results/*.json
download_data.py     downloads UCI HAR and MotionSense into data/raw/
test_har.py          tests (no person in train and test, train-only normalization, windows never
                     cross recordings, rotation keeps vector size, label mapping, ...)
results/             one JSON per run (settings, seed, per-person scores, predictions)
figures/             generated figures
```

## How to run

```bash
pip install -r requirements.txt
python download_data.py
python -m pytest -q
python run_experiments.py check
python run_experiments.py e1        # leave-one-subject-out with 3 CNN seeds takes an hour or two on CPU
python run_experiments.py e3
python run_experiments.py e4
python make_figures.py              # E2 is analysed here, from the E1 results
```

Finished runs are skipped, so an interrupted experiment can be restarted. Settings are the `CONFIG` dict at the top of
`har.py`. For a cheaper protocol set `p2_folds` to 10 (grouped 10-fold instead of leave-one-subject-out).
Not done: few-shot personalization, a pretrained model, a GRU.
