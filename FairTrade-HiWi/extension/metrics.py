"""
metrics.py
==========
Fairness metrics for single attributes and intersectional subgroups.

Definitions (implemented manually; cross-checked against fairlearn 0.13 in
`task2_intersectional.py`):

* Statistical Parity Difference (SPD) for a binary attribute s:
      SPD = P(yhat = 1 | s = 1) - P(yhat = 1 | s = 0)
  (signed; s = 0 is the protected group). This matches the convention of
  `utilities.find_statistical_parity_score` in the original repo.

* Intersectional SPD over the subgroups G (here: White Male, White Female,
  Non-White Male, Non-White Female):
      SPD_int = max_{g in G} P(yhat=1 | g)  -  min_{g in G} P(yhat=1 | g)
  i.e. the worst-case gap in positive prediction rates between any two
  subgroups. This is the "demographic parity difference" of fairlearn
  evaluated on the cartesian product of the attributes, and the quantity
  studied in the fairness-gerrymandering literature (Kearns et al., 2018).

References
----------
- Kearns, Neel, Roth, Wu. "Preventing Fairness Gerrymandering: Auditing and
  Learning for Subgroup Fairness", ICML 2018.
- fairlearn: Weerts et al., "Fairlearn: Assessing and Improving Fairness of
  AI Systems", JMLR 2023 (https://fairlearn.org).
"""

import numpy as np


def positive_rate(y_pred, mask):
    """P(yhat = 1) within the boolean mask; np.nan for empty groups."""
    y_pred = np.asarray(y_pred).ravel()
    mask = np.asarray(mask, dtype=bool).ravel()
    if mask.sum() == 0:
        return float("nan")
    return float(y_pred[mask].mean())


def spd_binary(y_pred, s):
    """Signed SPD  P(yhat=1|s=1) - P(yhat=1|s=0) for binary attribute s."""
    s = np.asarray(s).ravel()
    return positive_rate(y_pred, s == 1) - positive_rate(y_pred, s == 0)


def subgroup_positive_rates(y_pred, gender, race):
    """Positive prediction rate and size of the four intersectional
    subgroups. gender: 1=Male, 0=Female; race: 1=White, 0=Non-White."""
    gender = np.asarray(gender).ravel()
    race = np.asarray(race).ravel()
    groups = {
        "White Male": (race == 1) & (gender == 1),
        "White Female": (race == 1) & (gender == 0),
        "Non-White Male": (race == 0) & (gender == 1),
        "Non-White Female": (race == 0) & (gender == 0),
    }
    return {name: {"rate": positive_rate(y_pred, mask), "n": int(mask.sum())}
            for name, mask in groups.items()}


def intersectional_spd(y_pred, gender, race):
    """Worst-case positive-rate gap across the four intersectional
    subgroups (max rate - min rate)."""
    rates = [v["rate"] for v in
             subgroup_positive_rates(y_pred, gender, race).values()
             if not np.isnan(v["rate"])]
    return float(max(rates) - min(rates))
