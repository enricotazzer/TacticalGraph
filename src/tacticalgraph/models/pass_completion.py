"""Module 5 -- does knowing where everyone stood help predict whether a pass completes?

The claim under test, and the reason this is the module's headline rather than the pass-choice
policy: **a completion label is actually observed.** Which team-mate a player should have picked
is not, so a policy can only ever be scored against a value function this project invented. Pass
completion has a ground truth in the data, so it can be scored the way Modules 2-4 are -- against
explicit baselines, on a temporal split, with a pre-registered ablation.

The ablation is the finding:

    event_only   geometry an event stream already gives (length, angle, location)
    event+360    the same, plus who was standing in the way
    frame_only   the 360 features alone, as the mirror of `event_only`

`event+360` vs `event_only` is the whole question. Reporting only the enriched arm would be
claiming the 360 data helped without evidence, which is the trap `models/role_gnn.py` documents
for Module 2 and the same discipline applies here.

**The end-point arms are an upper bound.** A failed pass is recorded where it was stopped, so end
features carry outcome information; the `pre_pass_*` arms in `features/pass_options.py` are the
lower bound. **As the policy's reward this model also faces a distribution shift:** it is trained on
real end points (including interception points) but applied to team-mates' positions, which are
never interception points.

**Deliberately a logistic regression, not a network.** The feature count is 11 or 20, the sample
is ~100k passes, and the comparison of interest is between *feature sets* rather than between
model families -- a linear model makes the ablation a clean statement about information rather
than about capacity. It also trains in seconds anywhere, which matters because the sweep is run
on Kaggle. `torch` is deliberately not imported.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

MAX_ITERATIONS = 200
LEARNING_RATE = 0.5
L2_PENALTY = 1e-4


@dataclass
class CompletionModel:
    """Logistic regression with the standardiser it was fitted with.

    The scaler travels with the weights because it must be fitted on the training fold only --
    standardising against the whole corpus leaks the test fold's distribution into the features,
    the same rule `models/role_gnn.build_graphs` follows.
    """

    weights: np.ndarray
    bias: float
    mean: np.ndarray
    std: np.ndarray
    feature_names: tuple[str, ...]

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        matrix = frame[list(self.feature_names)].to_numpy(dtype=float)
        scaled = (matrix - self.mean) / self.std
        return _sigmoid(scaled @ self.weights + self.bias)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    # Split on sign rather than calling exp on a large positive z, which overflows to inf and
    # then produces nan rather than the 0.0 the maths says.
    out = np.empty_like(z, dtype=float)
    positive = z >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-z[positive]))
    exp_z = np.exp(z[~positive])
    out[~positive] = exp_z / (1.0 + exp_z)
    return out


def fit_completion_model(
    train: pd.DataFrame,
    feature_names: tuple[str, ...],
    label_column: str = "completed",
    iterations: int = MAX_ITERATIONS,
    learning_rate: float = LEARNING_RATE,
    l2: float = L2_PENALTY,
    seed: int = 0,
) -> CompletionModel:
    """Full-batch gradient descent on the log-loss. Small, deterministic, dependency-free."""
    matrix = train[list(feature_names)].to_numpy(dtype=float)
    labels = train[label_column].to_numpy(dtype=float)

    mean = matrix.mean(axis=0)
    std = matrix.std(axis=0)
    std[std < 1e-9] = 1.0
    scaled = (matrix - mean) / std

    rng = np.random.default_rng(seed)
    weights = rng.normal(scale=0.01, size=scaled.shape[1])
    # Start the intercept at the base rate's logit so the first steps improve the fit rather than
    # spend themselves rediscovering how often passes complete.
    base = float(np.clip(labels.mean(), 1e-6, 1 - 1e-6))
    bias = float(np.log(base / (1.0 - base)))

    n = len(labels)
    for _ in range(iterations):
        predicted = _sigmoid(scaled @ weights + bias)
        error = predicted - labels
        weights -= learning_rate * (scaled.T @ error / n + l2 * weights)
        bias -= learning_rate * float(error.mean())

    return CompletionModel(
        weights=weights, bias=bias, mean=mean, std=std, feature_names=tuple(feature_names)
    )


# --------------------------------------------------------------------------------------
# Baselines. Every module here reports against explicit ones; these are Module 5's.
# --------------------------------------------------------------------------------------


def baseline_base_rate(train: pd.DataFrame, test: pd.DataFrame, label: str = "completed") -> np.ndarray:
    """B0 -- the training fold's completion rate, for everyone.

    The floor any model has to clear to have learned anything at all. Passes complete ~80% of the
    time, so a model can look accurate while being worthless; this is what makes that visible.
    """
    return np.full(len(test), float(train[label].mean()))


def baseline_length_only(
    train: pd.DataFrame, test: pd.DataFrame, label: str = "completed"
) -> np.ndarray:
    """B1 -- logistic on pass length alone.

    The one thing everybody already knows about pass completion: long passes fail more. If
    `event_only` cannot beat this, the rest of the event geometry is noise; if `event+360` cannot,
    then knowing where the opponents stood adds nothing over knowing how far the ball travelled.
    """
    model = fit_completion_model(train, ("pass_length",), label_column=label)
    return model.predict(test)


def log_loss(labels: np.ndarray, predicted: np.ndarray) -> float:
    p = np.clip(predicted, 1e-6, 1 - 1e-6)
    return float(-np.mean(labels * np.log(p) + (1 - labels) * np.log(1 - p)))


def brier(labels: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.mean((predicted - labels) ** 2))


def roc_auc(labels: np.ndarray, predicted: np.ndarray) -> float:
    """Rank-based AUC, ties averaged. Written out rather than pulled from sklearn to keep this
    module dependency-free for the Kaggle run."""
    order = np.argsort(predicted, kind="mergesort")
    ranks = np.empty(len(predicted), dtype=float)
    ranks[order] = np.arange(1, len(predicted) + 1, dtype=float)

    sorted_scores = predicted[order]
    start = 0
    for index in range(1, len(sorted_scores) + 1):
        if index == len(sorted_scores) or sorted_scores[index] != sorted_scores[start]:
            if index - start > 1:
                ranks[order[start:index]] = ranks[order[start:index]].mean()
            start = index

    positives = labels == 1
    n_pos = int(positives.sum())
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((ranks[positives].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def score(labels: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    return {
        "log_loss": round(log_loss(labels, predicted), 5),
        "brier": round(brier(labels, predicted), 5),
        "auc": round(roc_auc(labels, predicted), 5),
    }
