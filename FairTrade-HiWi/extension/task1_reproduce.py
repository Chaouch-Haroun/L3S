
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from fairtrade_core import FairTradeRunner, set_seed, save_results
from data_utils import load_adult_with_groups

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def parse_args():
    p = argparse.ArgumentParser(description="Task 1: reproduce FairTrade on Adult")
    p.add_argument("--num_clients", type=int, default=3)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--communication_rounds", type=int, default=50)
    p.add_argument("--mobo_optimization_rounds", type=int, default=10)
    p.add_argument("--num_restarts", type=int, default=300,
                   help="acqf optimisation restarts (original: 300; use a "
                        "smaller value, e.g. 10, on a laptop CPU)")
    p.add_argument("--raw_samples", type=int, default=1024)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--time_budget", type=float, default=None,
                   help="optional seconds per invocation; the run "
                        "checkpoints after every round and resumes on the "
                        "next invocation (same final numbers)")
    return p.parse_args()


def plot_pareto(results, path):
    """Scatter all evaluated configurations and highlight the Pareto front."""
    hist = results["history"]
    viol = [m["fairness_violation"] for m in hist]
    bacc = [m["balanced_accuracy"] for m in hist]
    pareto = sorted([(-p["neg_violation"], p["balanced_accuracy"])
                     for p in results["pareto_front"]])
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.scatter(viol, bacc, s=18, alpha=0.45, label="evaluated configs")
    ax.plot([p[0] for p in pareto], [p[1] for p in pareto], "o-",
            color="crimson", label="Pareto front")
    ax.set_xlabel("|SPD| (gender)  -  lower is fairer")
    ax.set_ylabel("Balanced accuracy")
    ax.set_title("FairTrade on Adult: accuracy-fairness trade-off")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)


def main():
    args = parse_args()
    set_seed(args.seed)
    data = load_adult_with_groups(num_clients=args.num_clients)

    runner = FairTradeRunner(
        clients_data=data["clients_data"],
        X_test=data["X_test"], y_test=data["y_test"],
        train_groups={"gender": data["train_groups"]["gender"]},
        test_groups={"gender": data["test_groups"]["gender"]},
        epochs=args.epochs, fairness_aggregation="single", seed=args.seed)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    results = runner.run(
        communication_rounds=args.communication_rounds,
        mobo_optimization_rounds=args.mobo_optimization_rounds,
        num_restarts=args.num_restarts, raw_samples=args.raw_samples,
        checkpoint_path=os.path.join(RESULTS_DIR, "task1_checkpoint.pt"),
        time_budget=args.time_budget)
    if results is None:          # interrupted by time budget; rerun to resume
        raise SystemExit(3)
    results["config"] = vars(args)

    torch.save(runner.global_model.state_dict(),
               os.path.join(RESULTS_DIR, "task1_model.pt"))
    path = save_results(results, RESULTS_DIR, "task1")
    plot_pareto(results, os.path.join(RESULTS_DIR, "task1_pareto.png"))

    fm = results["final_metrics"]
    print("\n===== Task 1 summary =====")
    print(f"balanced accuracy : {fm['balanced_accuracy']:.4f}")
    print(f"accuracy          : {fm['accuracy']:.4f}")
    print(f"SPD (gender)      : {fm['spd']['gender']:.4f}")
    print(f"results saved to  : {path}")


if __name__ == "__main__":
    main()
