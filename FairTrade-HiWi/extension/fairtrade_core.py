"""
fairtrade_core.py
=================
A cleaned, reproducible re-implementation of the FairTrade training loop
(`FairTrade.py` in the repository root), kept as close as possible to the
original algorithm while fixing the issues that prevent the published script
from running:

Fixes applied (each is documented in BUGS.md and in the report):
  F1. `device = torch.device('mps')` (FairTrade.py:49) is Apple-only.
      -> `get_device()` selects cuda/cpu automatically.
  F2. `objectives, bal_acc_, fairness_notion_ = evaluate(alpha)`
      (FairTrade.py:268/270) unpacks 3 values from a function that returns a
      single tensor -> ValueError on the very first communication round.
      -> `evaluate()` here returns `(objectives, metrics)` explicitly.
  F3. No random seed anywhere -> `set_seed()` seeds python/numpy/torch.
  F4. The GP training input is recorded as the hard-coded point [100, 0.001]
      (FairTrade.py:274) even when `evaluate()` was actually called with
      `updated_alpha, updated_lr` -> we record the true (alpha, lr) that
      produced each objective vector.
  F5. Inside the MOBO loop the candidate is evaluated once per GP sub-model
      (nested loops over `model.models`, FairTrade.py:304-317), i.e. the
      *same* candidate triggers an extra federated round and the GP
      sub-models end up with inconsistent training sets -> each candidate is
      evaluated exactly once.
  F6. The qEHVI reference point (0.001, 0.001) is *better* than any
      achievable value of the first objective (-SPD <= 0), which makes the
      expected hypervolume improvement degenerate -> ref point (-1.0, 0.0),
      dominated by every feasible objective vector.

Everything else (model architecture, per-client full-batch training,
BCEWithLogitsLoss with per-sample pos_weight, DemographicParityLoss from
`constraint.py`, FedAvg aggregation, weighted-sum selection of the next
(alpha, lr)) deliberately follows the original code.
"""

import os
import sys
import json
import random
import time

import numpy as np
import torch
from torch import nn, optim
from sklearn.metrics import average_precision_score

# Make the original FairTrade modules importable from the repo root
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from constraint import DemographicParityLoss            # noqa: E402
from utilities import all_metrics                        # noqa: E402

from botorch.models import SingleTaskGP, ModelListGP     # noqa: E402
from gpytorch.mlls.sum_marginal_log_likelihood import (  # noqa: E402
    SumMarginalLogLikelihood,
)
from botorch import fit_gpytorch_mll                     # noqa: E402
from botorch.acquisition.multi_objective.monte_carlo import (  # noqa: E402
    qExpectedHypervolumeImprovement,
)
from botorch.acquisition.multi_objective.objective import (   # noqa: E402
    IdentityMCMultiOutputObjective,
)
from botorch.optim import optimize_acqf                  # noqa: E402
from botorch.sampling.normal import SobolQMCNormalSampler     # noqa: E402
from botorch.utils.multi_objective.box_decompositions.non_dominated import (  # noqa: E402
    FastNondominatedPartitioning,
)
from botorch.utils.multi_objective.pareto import is_non_dominated  # noqa: E402


def set_seed(seed: int = 42) -> None:
    """Seed python, numpy and torch for reproducibility (fix F3)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device() -> torch.device:
    """Portable device selection (fix F1; original hard-coded 'mps')."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def create_model(input_dim: int) -> nn.Module:
    """Same DNN as FairTrade.py:60-69 (incl. the final Sigmoid, kept for
    faithfulness even though training uses BCEWithLogitsLoss - see BUGS.md,
    finding B2)."""
    return nn.Sequential(
        nn.Linear(input_dim, 64),
        nn.ReLU(),
        nn.Linear(64, 32),
        nn.ReLU(),
        nn.Linear(32, 1),
        nn.Sigmoid(),
    )


def calculate_weights(targets: torch.Tensor,
                      cost_false_negatives: float = 10.0,
                      cost_false_positives: float = 1.0) -> torch.Tensor:
    """Per-sample positive weights, as in FairTrade.py:159-162."""
    return torch.where(targets == 1,
                       torch.tensor(cost_false_negatives, device=targets.device),
                       torch.tensor(cost_false_positives, device=targets.device))


def signed_spd(y_pred_cls: torch.Tensor, s: torch.Tensor) -> float:
    """Statistical parity difference  P(yhat=1 | s=1) - P(yhat=1 | s=0).

    Vectorised equivalent of `utilities.find_statistical_parity_score`
    (which ignores its `labels` argument). s=0 is the protected group
    (e.g. Female / Non-White).
    """
    y_pred_cls = y_pred_cls.float().view(-1)
    s = s.float().view(-1)
    rate_nonprot = y_pred_cls[s == 1].mean().item() if (s == 1).any() else 0.0
    rate_prot = y_pred_cls[s == 0].mean().item() if (s == 0).any() else 0.0
    return rate_nonprot - rate_prot


class FairTradeRunner:
    """Federated training + multi-objective Bayesian optimisation (MOBO).

    Parameters
    ----------
    clients_data : dict
        client -> {"X", "y", ...} exactly as produced by
        `load_data_utilities.load_dataset`.
    X_test, y_test : torch.Tensor
        Test split tensors.
    train_groups : dict
        attr_name -> {client_name: 0/1 tensor}; sensitive group membership
        per client, used in the *training* fairness loss.
    test_groups : dict
        attr_name -> array of 0/1 for the test set, used in the
        *evaluation* fairness objective.
    epochs : int
        Local training epochs per communication round (default 15, as in the
        README default configuration).
    fairness_aggregation : {'single', 'max', 'mean'}
        How per-attribute |SPD| values on the test set are combined into the
        scalar fairness objective handed to the MOBO. With one attribute all
        options coincide with the original objective (up to the |.|, see
        BUGS.md finding B4 on the signed objective).
    """

    def __init__(self, clients_data, X_test, y_test, train_groups,
                 test_groups, epochs=15, fairness_aggregation="single",
                 device=None, seed=42):
        self.device = device or get_device()
        self.seed = seed
        self.clients_data = clients_data
        self.X_test = X_test.to(self.device)
        self.y_test = y_test.to(self.device)
        self.train_groups = train_groups
        self.test_groups = {k: np.asarray(v) for k, v in test_groups.items()}
        self.epochs = epochs
        self.fairness_aggregation = fairness_aggregation
        self.global_model = create_model(X_test.shape[1]).to(self.device)
        self.history = []

    # ---------------- federated evaluation of one (alpha, lr) -------------

    def evaluate(self, alpha: float = 100.0, lr: float = 0.001):
        """One FedAvg communication round with fairness-regularised local
        training, then evaluation of the aggregated global model on the test
        set. Mirrors `FairTrade.py:evaluate` (fixes F1/F2 applied).

        Returns
        -------
        objectives : (1, 2) tensor  [-fairness_violation, balanced_accuracy]
            Both objectives are to be *maximised* by the MOBO.
        metrics : dict with all evaluation metrics for logging.
        """
        params = [torch.zeros_like(p.data) for p in self.global_model.parameters()]
        attr_names = list(self.train_groups.keys())

        for client_name in self.clients_data.keys():
            client = self.clients_data[client_name]
            X1 = client["X"].to(self.device)
            y1 = client["y"].to(self.device)
            model1 = create_model(X1.shape[1]).to(self.device)
            model1.load_state_dict(self.global_model.state_dict())
            optimizer1 = optim.Adam(model1.parameters(), lr=lr)
            # one DemographicParityLoss per sensitive attribute
            dp_losses = {a: DemographicParityLoss(alpha=alpha) for a in attr_names}
            s_tensors = {a: self.train_groups[a][client_name].to(self.device)
                         for a in attr_names}

            for _epoch in range(self.epochs):
                optimizer1.zero_grad()
                y_pred = model1(X1)
                weights = calculate_weights(y1).to(self.device)
                criterion = torch.nn.BCEWithLogitsLoss(pos_weight=weights)
                # fairness term: combine the per-attribute DP losses
                fair_terms = [dp_losses[a](X1, y_pred, s_tensors[a])
                              for a in attr_names]
                if len(fair_terms) == 1:
                    fairness_loss = fair_terms[0]
                elif self.fairness_aggregation == "max":
                    fairness_loss = torch.stack(fair_terms).max()
                else:
                    fairness_loss = torch.stack(fair_terms).mean()
                loss = criterion(y_pred.view(-1), y1) + fairness_loss
                loss.backward()
                optimizer1.step()

            # accumulate the client's parameters for FedAvg
            for param, param_sum in zip(model1.parameters(), params):
                param_sum.add_(param.data)

        # FedAvg aggregation (as in FairTrade.py:203-208)
        average_params = [p / len(self.clients_data) for p in params]
        with torch.no_grad():
            for p_glob, p_avg in zip(self.global_model.parameters(), average_params):
                p_glob.copy_(p_avg)

        return self._test_metrics(alpha, lr)

    def _test_metrics(self, alpha, lr):
        """Evaluate the current global model on the held-out test set."""
        self.global_model.eval()
        with torch.no_grad():
            y_pred = self.global_model(self.X_test).squeeze()
            y_pred_cls = y_pred.round()
            (sens, spec, bal_acc, g_mean, fn_r, fp_r, prec, f1,
             acc, auc) = all_metrics(self.y_test.cpu(), y_pred.cpu())
            spds = {a: signed_spd(y_pred_cls.cpu(),
                                  torch.tensor(self.test_groups[a]))
                    for a in self.test_groups}
            abs_spds = {a: abs(v) for a, v in spds.items()}
            if self.fairness_aggregation == "mean":
                violation = float(np.mean(list(abs_spds.values())))
            else:  # 'single' and 'max' -> worst case across attributes
                violation = float(max(abs_spds.values()))
            auprc = average_precision_score(self.y_test.cpu(), y_pred.cpu())

        metrics = {"alpha": float(alpha), "lr": float(lr),
                   "balanced_accuracy": float(bal_acc), "accuracy": float(acc),
                   "auc": float(auc), "auprc": float(auprc),
                   "sensitivity": float(sens), "specificity": float(spec),
                   "spd": spds, "abs_spd": abs_spds,
                   "fairness_violation": violation}
        self.history.append(metrics)
        objectives = torch.tensor([[-violation, bal_acc]], dtype=torch.float64)
        return objectives, metrics

    # ------------------------------ MOBO ----------------------------------

    def run(self, communication_rounds=50, mobo_optimization_rounds=10,
            num_restarts=300, raw_samples=1024, verbose=True,
            checkpoint_path=None, time_budget=None):
        """Outer FairTrade loop: alternate federated rounds with MOBO over
        the hyper-parameters (alpha, lr). Structure follows
        FairTrade.py:257-330 with fixes F2/F4/F5/F6 applied.

        checkpoint_path / time_budget make long runs interruptible: the full
        state (model, history, RNG states, next round) is saved after every
        communication round; when `time_budget` seconds have elapsed the
        method returns None and a later call resumes from the checkpoint.
        This does not change the computation - a run with checkpoints
        produces exactly the same numbers as an uninterrupted one.
        """
        start_time = time.time()
        bounds = torch.tensor([[100.0, 0.0], [2000.0, 0.01]], dtype=torch.float64)
        ref_point = torch.tensor([-1.0, 0.0], dtype=torch.float64)   # fix F6
        updated_alpha, updated_lr = 100.0, 0.001
        start_round = 0

        if checkpoint_path and os.path.exists(checkpoint_path):
            from data_utils import torch_load_full
            ck = torch_load_full(checkpoint_path)
            self.global_model.load_state_dict(ck["model"])
            self.history = ck["history"]
            start_round = ck["next_round"]
            updated_alpha, updated_lr = ck["alpha"], ck["lr"]
            random.setstate(ck["py_rng"])
            np.random.set_state(ck["np_rng"])
            torch.set_rng_state(ck["torch_rng"])
            if start_round >= communication_rounds:
                return self._finalise()

        for rnd in range(start_round, communication_rounds):
            objectives, metrics = self.evaluate(updated_alpha, updated_lr)
            if verbose:
                spd_str = {k: round(v, 4) for k, v in metrics["spd"].items()}
                print(f"[round {rnd + 1}/{communication_rounds}] "
                      f"alpha={updated_alpha:.1f} lr={updated_lr:.5f} "
                      f"bal_acc={metrics['balanced_accuracy']:.4f} "
                      f"violation={metrics['fairness_violation']:.4f} "
                      f"spd={spd_str}", flush=True)

            # GP is (re-)initialised each round on the true evaluated point,
            # as in the original code -- but recording the *actual* (alpha,
            # lr) instead of the hard-coded [100, 0.001] (fix F4).
            train_x = torch.tensor([[updated_alpha, updated_lr]], dtype=torch.float64)
            train_y = objectives.clone()

            for _i in range(mobo_optimization_rounds):
                models = [SingleTaskGP(train_x, train_y[:, j].unsqueeze(-1))
                          for j in range(train_y.shape[-1])]
                model = ModelListGP(*models)
                mll = SumMarginalLogLikelihood(model.likelihood, model)
                fit_gpytorch_mll(mll)
                acq_func = qExpectedHypervolumeImprovement(
                    model=model,
                    ref_point=ref_point,
                    sampler=SobolQMCNormalSampler(sample_shape=torch.Size([128])),
                    objective=IdentityMCMultiOutputObjective(outcomes=[0, 1]),
                    partitioning=FastNondominatedPartitioning(ref_point, Y=train_y),
                )
                candidate, _ = optimize_acqf(
                    acq_function=acq_func, bounds=bounds, q=1,
                    num_restarts=num_restarts, raw_samples=raw_samples,
                    options={"batch_limit": 5, "maxiter": 200},
                )
                cand_alpha = float(candidate[0, 0])
                cand_lr = float(candidate[0, 1])
                new_objectives, _m = self.evaluate(cand_alpha, cand_lr)  # fix F5
                train_x = torch.cat([train_x, candidate.double()])
                train_y = torch.cat([train_y, new_objectives])

            # weighted-sum selection of the next (alpha, lr), as in
            # FairTrade.py:318-330 (weights 0.6 fairness / 0.4 bal. acc.)
            weights = torch.tensor([0.6, 0.4], dtype=torch.float64)
            best_idx = (train_y * weights).sum(dim=1).argmax()
            updated_alpha, updated_lr = train_x[best_idx].tolist()

            if checkpoint_path:
                torch.save({"model": self.global_model.state_dict(),
                            "history": self.history,
                            "next_round": rnd + 1,
                            "alpha": updated_alpha, "lr": updated_lr,
                            "py_rng": random.getstate(),
                            "np_rng": np.random.get_state(),
                            "torch_rng": torch.get_rng_state()},
                           checkpoint_path)
            if (time_budget is not None
                    and time.time() - start_time > time_budget
                    and rnd + 1 < communication_rounds):
                print(f"[checkpoint] time budget reached after round "
                      f"{rnd + 1}/{communication_rounds}; rerun to resume.",
                      flush=True)
                return None

        return self._finalise()

    def _finalise(self):
        """Compute the Pareto front over all evaluated configurations."""
        final_metrics = self.history[-1]
        hist_y = torch.tensor(
            [[-m["fairness_violation"], m["balanced_accuracy"]]
             for m in self.history], dtype=torch.float64)
        pareto_mask = is_non_dominated(hist_y)
        pareto = [{"neg_violation": row[0], "balanced_accuracy": row[1],
                   "alpha": self.history[i]["alpha"], "lr": self.history[i]["lr"]}
                  for i, row in enumerate(hist_y.tolist()) if pareto_mask[i]]
        return {"final_metrics": final_metrics,
                "pareto_front": pareto,
                "history": self.history}


def save_results(results, out_dir, tag):
    """Persist the metrics history + Pareto front as JSON."""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{tag}_results.json")
    with open(path, "w") as fh:
        json.dump(results, fh, indent=2)
    return path
