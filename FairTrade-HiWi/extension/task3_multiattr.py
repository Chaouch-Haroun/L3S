
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from fairtrade_core import FairTradeRunner, create_model, set_seed, save_results
from data_utils import load_adult_with_groups
from metrics import spd_binary, intersectional_spd

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def parse_args():
    p = argparse.ArgumentParser(description="Task 3: multi-attribute FairTrade")
    p.add_argument("--num_clients", type=int, default=3)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--communication_rounds", type=int, default=50)
    p.add_argument("--mobo_optimization_rounds", type=int, default=10)
    p.add_argument("--num_restarts", type=int, default=300)
    p.add_argument("--raw_samples", type=int, default=1024)
    p.add_argument("--aggregation", choices=["max", "mean"], default="max",
                   help="how the per-attribute fairness terms are combined")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--time_budget", type=float, default=None,
                   help="optional seconds per invocation; the run "
                        "checkpoints after every round and resumes on the "
                        "next invocation (same final numbers)")
    return p.parse_args()


def eval_model(model, X_test, gender, race):
    """SPDs + intersectional SPD of a trained model on the test set."""
    model.eval()
    with torch.no_grad():
        y_pred = model(X_test).squeeze().round().numpy().astype(int)
    return {"spd_gender": abs(spd_binary(y_pred, gender)),
            "spd_race": abs(spd_binary(y_pred, race)),
            "spd_intersectional": intersectional_spd(y_pred, gender, race)}


def main():
    args = parse_args()
    set_seed(args.seed)
    data = load_adult_with_groups(num_clients=args.num_clients)
    gender, race = data["test_groups"]["gender"], data["test_groups"]["race"]

    runner = FairTradeRunner(
        clients_data=data["clients_data"],
        X_test=data["X_test"], y_test=data["y_test"],
        train_groups=data["train_groups"],       # gender AND race
        test_groups=data["test_groups"],
        epochs=args.epochs, fairness_aggregation=args.aggregation,
        seed=args.seed)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    results = runner.run(
        communication_rounds=args.communication_rounds,
        mobo_optimization_rounds=args.mobo_optimization_rounds,
        num_restarts=args.num_restarts, raw_samples=args.raw_samples,
        checkpoint_path=os.path.join(RESULTS_DIR, "task3_checkpoint.pt"),
        time_budget=args.time_budget)
    if results is None:          # interrupted by time budget; rerun to resume
        raise SystemExit(3)
    results["config"] = vars(args)
    torch.save(runner.global_model.state_dict(),
               os.path.join(RESULTS_DIR, "task3_model.pt"))

    # fairness profile of the multi-attribute model
    multi = eval_model(runner.global_model, data["X_test"], gender, race)
    multi["balanced_accuracy"] = results["final_metrics"]["balanced_accuracy"]
    results["fairness_profile"] = multi

    # compare with the single-attribute Task 1 model, if available
    single = None
    t1_model_path = os.path.join(RESULTS_DIR, "task1_model.pt")
    t1_json_path = os.path.join(RESULTS_DIR, "task1_results.json")
    if os.path.exists(t1_model_path):
        m1 = create_model(data["X_test"].shape[1])
        m1.load_state_dict(torch.load(t1_model_path, map_location="cpu"))
        single = eval_model(m1, data["X_test"], gender, race)
        if os.path.exists(t1_json_path):
            with open(t1_json_path) as fh:
                single["balanced_accuracy"] = \
                    json.load(fh)["final_metrics"]["balanced_accuracy"]
        results["task1_fairness_profile"] = single

    path = save_results(results, RESULTS_DIR, "task3")

    # comparison table + chart
    keys = ["spd_gender", "spd_race", "spd_intersectional", "balanced_accuracy"]
    with open(os.path.join(RESULTS_DIR, "task3_comparison.csv"), "w") as fh:
        fh.write("metric,task1_single_attribute,task3_multi_attribute\n")
        for k in keys:
            s = f"{single[k]:.4f}" if single and k in single else "n/a"
            fh.write(f"{k},{s},{multi.get(k, float('nan')):.4f}\n")

    if single:
        x = np.arange(len(keys))
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        b1 = ax.bar(x - 0.2, [single.get(k, np.nan) for k in keys], 0.4,
                    label="Task 1 (gender only)", color="#4878a8")
        b2 = ax.bar(x + 0.2, [multi.get(k, np.nan) for k in keys], 0.4,
                    label=f"Task 3 (gender+race, {args.aggregation})",
                    color="#c44e52")
        ax.bar_label(b1, fmt="%.3f", fontsize=8)
        ax.bar_label(b2, fmt="%.3f", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(["SPD\ngender", "SPD\nrace",
                            "SPD\nintersectional", "balanced\naccuracy"])
        ax.legend()
        ax.set_title("Single- vs multi-attribute fairness optimisation")
        fig.tight_layout()
        fig.savefig(os.path.join(RESULTS_DIR, "task3_comparison.png"), dpi=160)

    print("\n===== Task 3 summary =====")
    print(f"aggregation       : {args.aggregation}")
    for k in keys:
        s = f"{single[k]:.4f}" if single and k in single else "  n/a "
        print(f"{k:20s}: task1={s}  task3={multi.get(k, float('nan')):.4f}")
    print(f"results saved to  : {path}")


if __name__ == "__main__":
    main()
