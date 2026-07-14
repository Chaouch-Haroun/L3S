"""
data_utils.py
=============
Thin wrapper around the original `load_data_utilities.load_dataset` that
additionally exposes the *race* attribute (needed for Tasks 2 and 3).

Design note: the original loader keeps every encoded column - including the
sensitive attributes `sex` and `race` - inside the feature matrix X. We
therefore do NOT modify the original preprocessing at all; we simply read the
two sensitive columns back out of the client/test tensors. This keeps the
diff to the published pipeline minimal and guarantees that Task 1 (original
pipeline) and Tasks 2-3 (extension) see byte-identical data.

Encoding reminders (LabelEncoder is fit alphabetically on the full column):
  sex : Female -> 0, Male -> 1         (0 = protected group)
  race: Amer-Indian-Eskimo -> 0, Asian-Pac-Islander -> 1, Black -> 2,
        Other -> 3, White -> 4
We binarise race as White (=4) vs Non-White, with Non-White as the protected
group, mirroring the binary treatment of gender.
"""

import os
import sys

import numpy as np
import pandas as pd
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from load_data_utilities import load_dataset  # noqa: E402

ADULT_CSV = os.path.join(REPO_ROOT, "datasets", "adult.csv")


def torch_load_full(path):
    """torch.load that works across torch versions: newer torch defaults to
    weights_only=True, which rejects the numpy objects in our cache."""
    try:
        return torch.load(path, weights_only=False)
    except TypeError:  # torch < 1.13 has no weights_only argument
        return torch.load(path)


def white_code() -> int:
    """Return the LabelEncoder code of 'White' in the raw adult.csv
    (computed from the data instead of hard-coding the value 4)."""
    raw_race = pd.read_csv(ADULT_CSV, usecols=["race"])["race"]
    return int(np.where(np.sort(raw_race.unique()) == "White")[0][0])


def load_adult_with_groups(num_clients: int = 3,
                           distribution_type: str = "random",
                           use_cache: bool = True):
    """Load the Adult dataset through the *original* FairTrade pipeline and
    additionally return binary gender and race group indicators for every
    client and for the test set.

    The result is cached under extension/results/ because the original
    loader runs propensity-score matching (needed only for the causal/ATE
    notion) on every client, which takes ~30 s. The pipeline is fully
    deterministic (train_test_split(random_state=42), no shuffling in
    `load_adult`), so the cache is byte-equivalent to a fresh load.

    Returns a dict with keys:
      clients_data, X_test, y_test, column_names,
      train_groups  : {"gender"|"race" -> {client_name -> 0/1 tensor}}
      test_groups   : {"gender"|"race" -> np.ndarray of 0/1}
    """
    cache = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results",
                         f"data_cache_c{num_clients}_{distribution_type}_s42.pt")
    if use_cache and os.path.exists(cache):
        return torch_load_full(cache)

    clients_data, X_test, y_test, sex_list, column_names, ytest_potential = \
        load_dataset(ADULT_CSV, "adult", num_clients, "sex", distribution_type)

    sex_idx = column_names.index("sex")
    race_idx = column_names.index("race")
    wc = white_code()

    train_gender, train_race = {}, {}
    for name, client in clients_data.items():
        X = client["X"]
        train_gender[name] = X[:, sex_idx].float()
        train_race[name] = (X[:, race_idx] == wc).float()

    test_gender = X_test[:, sex_idx].numpy().astype(int)
    test_race = (X_test[:, race_idx].numpy() == wc).astype(int)

    result = {
        "clients_data": clients_data,
        "X_test": X_test,
        "y_test": y_test,
        "column_names": column_names,
        "train_groups": {"gender": train_gender, "race": train_race},
        "test_groups": {"gender": test_gender, "race": test_race},
    }
    if use_cache:
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        torch.save(result, cache)
    return result
