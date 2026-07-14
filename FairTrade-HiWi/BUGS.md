# Task 4 — Code Review & Bug Hunt (full version)

A condensed one-page version of this document is in the PDF report. Line
numbers refer to the `main` branch of `L3S/FairTrade` at the time of writing.

## B1 — The published main script crashes on the first round (reproducibility)

**Where:** `FairTrade.py`, main loop, lines 268 and 270:
```python
objectives, bal_acc_, fairness_notion_ = evaluate(alpha)
```
**Why it is a problem:** `evaluate()` (line 164) returns a single `(1, 2)`
tensor, so unpacking into three variables raises
`ValueError: not enough values to unpack` on the very first communication
round. Combined with the hard-coded Apple-only device
(`torch.device('mps')`, line 49), the script cannot be executed as published
on a Linux/CPU machine at all.
**Effect:** the exact code in the repository cannot have produced the paper's
numbers; whichever version did is not the one published.
**Fix:** return `(objectives, metrics)` explicitly and select the device with
a cuda/cpu fallback (implemented in `extension/fairtrade_core.py`, fixes F1/F2).

## B2 — Double sigmoid: BCEWithLogitsLoss applied to probabilities

**Where:** `FairTrade.py` lines 60–69 (`create_model` ends in `nn.Sigmoid()`)
vs. lines 183/188 (`criterion = torch.nn.BCEWithLogitsLoss(...)`), and
additionally `constraint.py` line 25 (`out = torch.sigmoid(out)` inside
`ConstraintLoss.forward`).
**Why it is a problem:** `BCEWithLogitsLoss` applies a sigmoid internally, so
the training loss is computed on `sigmoid(sigmoid(z)) ∈ [0.5, 0.731]`. The
loss can never reach its minimum (targets 0/1 are unreachable), gradients are
strongly attenuated, and the per-sample `pos_weight` re-weighting acts on a
distorted scale. The fairness constraint suffers the same double squashing,
so the effective strength of `alpha` — the very hyper-parameter the MOBO
optimises — is much smaller than nominal.
**Effect:** slower, biased training; the (alpha, lr) values found by the MOBO
compensate for a distortion rather than reflecting a real trade-off.
**Fix:** remove the final `Sigmoid` from the model and round
`sigmoid(logits)` only at evaluation time, or keep the `Sigmoid` and use
`BCELoss` with per-sample `weight`. (Kept as-is in our reproduction for
faithfulness; flagged here.)

## B3 — Data leakage: preprocessing fit on the full dataset before splitting

**Where:** `load_data_utilities.py`, `load_adult` lines 72–80 (LabelEncoder
and `StandardScaler.fit_transform` on the complete dataframe), while the
train/test split happens only later in `load_dataset` (line ~803); same
pattern in `load_adult_age` lines 199–207, which additionally re-fits the
scaler for `age` separately on each client and on the test set.
**Why it is a problem:** the scaler's mean/std contain information about the
test set, a textbook train–test leak. In a *federated* setting it is also a
conceptual violation: a global scaler fit over all clients' raw data assumes
the server can see raw client data — exactly what FL forbids.
**Effect:** mildly optimistic accuracy estimates; more importantly, the
pipeline does not match the FL threat model claimed in the paper.
**Fix:** fit encoders/scalers on the training portion only (or per client)
and apply `transform` to the test set; for the age-based split, use one
shared scaler.

## B4 — The MOBO maximises the *signed* SPD, rewarding reverse discrimination

**Where:** `utilities.py`, `find_statistical_parity_score` (lines 86–120)
returns the signed difference `P(ŷ=1|s≠0) − P(ŷ=1|s=0)` (it also silently
ignores its `labels` argument); `FairTrade.py` line 234 builds the objective
as `-stat_parity`.
**Why it is a problem:** maximising `-SPD` does not drive SPD towards 0 — it
drives it towards −∞. A model that heavily favours the protected group
(SPD < 0) dominates a perfectly fair one (SPD = 0) in the optimisation.
**Effect:** on Adult the SPD happens to stay positive, so the issue is
latent, but on datasets/attributes where the sign can flip, the "fairest"
Pareto points are actually the most anti-fair ones.
**Fix:** optimise `-|SPD|` (done in `extension/fairtrade_core.py`).

## B5 — Degenerate qEHVI reference point

**Where:** `FairTrade.py` lines 281–288: `ref_point = (0.0001, 0.001)` for
the partitioning and `(0.001, 0.001)` inside `qExpectedHypervolumeImprovement`
(two inconsistent values).
**Why it is a problem:** for maximisation the reference point must be
dominated by all attainable objective vectors. The first objective,
`-stat_parity`, is ≤ 0 on Adult, i.e. *worse* than the reference value
0.001. The hypervolume box is empty, the expected improvement is ~0
everywhere, and the acquisition optimiser returns essentially arbitrary
candidates.
**Effect:** the "Bayesian optimisation" largely degenerates to random
search; results become noise-driven.
**Fix:** use e.g. `ref_point = (−1.0, 0.0)` (fix F6 in the extension).

## B6 — GP bookkeeping mismatch & duplicated candidate evaluation

**Where:** `FairTrade.py` line 274 (`x_input = [100, 0.001]` hard-coded, even
when the objectives came from `evaluate(updated_alpha, updated_lr)`), and
lines 304–317 (nested duplicated loops over `model.models` with the loop
variable `i` shadowed; `evaluate(candidate)` is invoked once per sub-model).
**Why it is a problem:** (a) the GP is trained on wrong x→y pairs; (b) each
MOBO step silently runs an extra federated round for the same candidate, and
since `evaluate()` mutates the persistent `global_model`, the two GP
sub-models are fed objectives from *different* model states; (c) the GP is
re-initialised every communication round with a single point, discarding all
history.
**Effect:** the surrogate model does not model the true objective landscape;
doubled runtime per MOBO step.
**Fix:** record the actual (alpha, lr), evaluate each candidate exactly once,
and accumulate observations (fixes F4/F5).

## B7 — `--fairness_notion ate` crashes with a NameError

**Where:** `constraint.py` lines 81 and 117:
`AverageTreatmentEffectLoss.__init__` calls
`super(EqualOpportunityLoss, self).__init__(...)` — `EqualOpportunityLoss`
does not exist anywhere in the codebase (the class was evidently renamed
without updating the `super()` calls).
**Why it is a problem:** the causal-fairness configuration advertised in the
README/paper (`'ate'`) raises `NameError` on construction.
**Effect:** only the `stat_parity` branch of the framework is runnable.
**Fix:** `super().__init__(...)` (Python 3 style) removes the stale name.

## B8 — Swapped arguments in the ATE evaluation

**Where:** `FairTrade.py` line 221:
`ate = find_ate_2(y_pred_cls.cpu(), ytest_potential, sex_list)` but the
signature is `find_ate_2(y_potential, predictions, protected_attr)`
(`utilities.py` line 197).
**Why it is a problem:** predictions are used as potential outcomes and vice
versa. The reported "ATE" is a TPR-style quantity conditioned on the wrong
variable.
**Fix:** `find_ate_2(ytest_potential, y_pred_cls.cpu(), sex_list)` — and a
keyword-only signature to prevent silent transposition.

## Minor observations

* `calculate_weights` (`FairTrade.py:159–162`) ignores its
  `cost_false_negatives` argument and hard-codes 10.
* `evaluate()` prints `round` (line 224), reading the *global* loop variable —
  it works only by accident of scoping.
* `sensitive_feature` (`sex`, `race`) remains inside the feature matrix X, so
  the model can use the protected attribute directly (disparate-treatment
  concern; worth an explicit statement in the paper).
* No `results/adult` directory in the repo: the final `np.save` calls crash
  with `FileNotFoundError` after a full training run (output is lost).
* `requirements.txt` pins `scikit-learn==0.24.2`, which does not build on
  Python 3.10+ — the stated Python version of this challenge.

## Paper-vs-code mismatches (found by comparing with the AAAI-24 paper)

* **Unweighted aggregation:** the paper (Eq. 1, 6, 7) weights client
  contributions by dataset size w_k = |D_k| / Σ|D_j|, but `FairTrade.py`
  lines 200–208 average parameters with equal weights
  (`param_sum / len(clients_data)`). With the attribute-based (age) split the
  client sizes differ substantially, so the implemented aggregation is not
  the one analysed in the paper.
* **Server-side fairness:** the paper computes the global discrimination
  score by *secure aggregation of client-side metrics* (Eq. 6, Algorithm 1
  line 5); `FairTrade.py` line 216 instead computes SPD directly on a
  centralized held-out test set — which requires exactly the kind of global
  data access that the FL setting excludes (fine as an *evaluation* device,
  but it is presented as part of the protocol).
* **Table 2 of the paper is not reproducible with the published code:** the
  causal (FACE) configuration crashes with the `NameError` described in B7,
  so only the statistical-parity results (Tables 1/3) can be approached.
