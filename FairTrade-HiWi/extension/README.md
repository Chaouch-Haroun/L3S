# HiWi Selection Challenge — Extension of FairTrade

Candidate: Mohamed Haroun Chaouch (harounchewech@hotmail.com)

All my modifications live in this `extension/` folder (plus `BUGS.md` in the
repository root). **No original file was modified**, so `git diff` against
upstream `L3S/FairTrade` shows only added files.

## Layout

| File                      | Purpose                                                                                                                                                                                                                                                                                 |
| ------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `fairtrade_core.py`       | Cleaned, seeded re-implementation of the `FairTrade.py` training loop (FedAvg + fairness-regularised local training + qEHVI MOBO over `(alpha, lr)`). The six minimal fixes F1–F6 needed to make the published pipeline run are documented in its module docstring and in `../BUGS.md`. |
| `data_utils.py`           | Wrapper around the _original_ `load_data_utilities.load_dataset` that also exposes the race attribute (the original preprocessing is reused unchanged).                                                                                                                                 |
| `metrics.py`              | Manual SPD + intersectional SPD implementations (cross-checked against fairlearn).                                                                                                                                                                                                      |
| `task1_reproduce.py`      | Task 1 — reproduce FairTrade on Adult (gender).                                                                                                                                                                                                                                         |
| `task2_intersectional.py` | Task 2 — intersectional fairness evaluation (gender × race).                                                                                                                                                                                                                            |
| `task3_multiattr.py`      | Task 3 — joint fairness optimisation for gender AND race.                                                                                                                                                                                                                               |
| `results/`                | All generated results (JSON, CSV, PNG, model checkpoints).                                                                                                                                                                                                                              |

## Setup

Python 3.10+, CPU is enough.

```bash
pip install -r extension/requirements.txt
```

## Running the tasks (from the repository root)

```bash
# Task 1 — laptop-friendly budget used for the results in the report
python extension/task1_reproduce.py --communication_rounds 15 \
    --mobo_optimization_rounds 5 --num_restarts 10 --raw_samples 128

# Task 2 — needs the model produced by Task 1
python extension/task2_intersectional.py

# Task 3 — same budget as Task 1, worst-case (max) aggregation
python extension/task3_multiattr.py --communication_rounds 15 \
    --mobo_optimization_rounds 5 --num_restarts 10 --raw_samples 128
```

Without arguments, the scripts use the full default budget of the original
README (50 communication rounds × 10 MOBO rounds, 300 acquisition restarts).
That is faithful but slow on a CPU (>1 h); the reduced budget above finishes
in a few minutes and is the configuration reported in the PDF.
All scripts are seeded (`--seed 42` by default): re-running them regenerates
exactly the reported numbers, figures and tables.

## Reproducibility notes / environment issues encountered

- The published `FairTrade.py` does not run as-is: `torch.device('mps')` is
  Apple-only and line 268 unpacks 3 values from a 1-tuple return
  (crashes on round 1). See `../BUGS.md` (B1) — this is why the tasks are run
  through `fairtrade_core.py`, which reproduces the algorithm with minimal,
  documented fixes.
- The pinned `scikit-learn==0.24.2` in the original `requirements.txt` does
  not build on Python 3.10; `extension/requirements.txt` pins working
  versions of all dependencies.
- `psmpy` (propensity-score matching for the causal/ATE branch) is still
  required at import time by `load_data_utilities.py` and is therefore kept
  in the requirements even though the statistical-parity tasks do not use
  the potential outcomes.
