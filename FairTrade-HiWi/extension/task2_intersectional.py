
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from fairtrade_core import create_model, set_seed
from data_utils import load_adult_with_groups
from metrics import (spd_binary, subgroup_positive_rates, intersectional_spd,
                     positive_rate)

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
MODEL_PATH = os.path.join(RESULTS_DIR, "task1_model.pt")
SEED = 42


def fairlearn_crosscheck(y_pred, gender, race):
    """Cross-check the manual metrics with fairlearn (cited in the report).
    Returns None if fairlearn is not installed."""
    try:
        from fairlearn.metrics import demographic_parity_difference
    except ImportError:
        return None
    y_dummy = np.zeros_like(y_pred)  # DP difference ignores true labels
    inter = [f"{'W' if r else 'NW'}-{'M' if g else 'F'}"
             for g, r in zip(gender, race)]
    return {
        "gender": float(demographic_parity_difference(
            y_dummy, y_pred, sensitive_features=np.asarray(gender))),
        "race": float(demographic_parity_difference(
            y_dummy, y_pred, sensitive_features=np.asarray(race))),
        "intersectional": float(demographic_parity_difference(
            y_dummy, y_pred, sensitive_features=np.asarray(inter))),
    }


def main():
    set_seed(SEED)
    data = load_adult_with_groups(num_clients=3)
    X_test, y_test = data["X_test"], data["y_test"]
    gender = data["test_groups"]["gender"]
    race = data["test_groups"]["race"]

    if not os.path.exists(MODEL_PATH):
        raise SystemExit("Run extension/task1_reproduce.py first "
                         f"(missing {MODEL_PATH})")
    model = create_model(X_test.shape[1])
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()
    with torch.no_grad():
        y_pred = model(X_test).squeeze().round().numpy().astype(int)

    # per-attribute SPD 
    spd_gender = spd_binary(y_pred, gender)
    spd_race = spd_binary(y_pred, race)

    # intersectional subgroups
    subgroups = subgroup_positive_rates(y_pred, gender, race)
    spd_inter = intersectional_spd(y_pred, gender, race)
    overall_rate = positive_rate(y_pred, np.ones_like(y_pred, dtype=bool))

    crosscheck = fairlearn_crosscheck(y_pred, gender, race)

    # table
    rows = [("SPD gender (Male - Female)", abs(spd_gender)),
            ("SPD race (White - Non-White)", abs(spd_race)),
            ("Intersectional SPD (max - min subgroup)", spd_inter)]
    with open(os.path.join(RESULTS_DIR, "task2_intersectional.csv"), "w") as fh:
        fh.write("metric,value\n")
        for name, val in rows:
            fh.write(f"{name},{val:.4f}\n")
        fh.write(f"overall positive rate,{overall_rate:.4f}\n")
        for name, v in subgroups.items():
            fh.write(f"positive rate {name} (n={v['n']}),{v['rate']:.4f}\n")

    summary = {"spd_gender_signed": spd_gender, "spd_race_signed": spd_race,
               "spd_gender_abs": abs(spd_gender), "spd_race_abs": abs(spd_race),
               "intersectional_spd": spd_inter,
               "subgroup_positive_rates": subgroups,
               "overall_positive_rate": overall_rate,
               "fairlearn_crosscheck": crosscheck}
    with open(os.path.join(RESULTS_DIR, "task2_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)

    # bar chart
    plt.rcParams.update({"font.size": 9})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2))
    names = ["SPD\ngender", "SPD\nrace", "Intersectional\nSPD"]
    vals = [abs(spd_gender), abs(spd_race), spd_inter]
    bars = ax1.bar(names, vals, color=["#4878a8", "#4878a8", "#c44e52"])
    ax1.bar_label(bars, fmt="%.3f")
    ax1.set_ylabel("Statistical parity difference")
    ax1.set_title("Per-attribute vs intersectional SPD")

    sg_names = list(subgroups.keys())
    sg_rates = [subgroups[n]["rate"] for n in sg_names]
    bars2 = ax2.bar([n.replace(" ", "\n") for n in sg_names], sg_rates,
                    color="#6aa84f")
    ax2.bar_label(bars2, fmt="%.3f")
    ax2.axhline(overall_rate, ls="--", c="gray", label="overall rate")
    ax2.tick_params(axis="x", labelsize=8)
    ax1.tick_params(axis="x", labelsize=8)
    ax2.set_ylabel("P(yhat = 1)")
    ax2.set_title("Positive rate per subgroup")
    ax2.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "task2_intersectional.png"), dpi=160)

    # console summary
    print("===== Task 2 summary =====")
    for name, val in rows:
        print(f"{name:45s}: {val:.4f}")
    print(f"{'overall positive rate':45s}: {overall_rate:.4f}")
    for name, v in subgroups.items():
        print(f"  P(yhat=1 | {name:17s}) (n={v['n']:5d}): {v['rate']:.4f}")
    if crosscheck:
        print("fairlearn cross-check:", {k: round(v, 4)
                                         for k, v in crosscheck.items()})


if __name__ == "__main__":
    main()
