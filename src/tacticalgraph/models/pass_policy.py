"""Module 5, exploratory layer -- which visible team-mate should the ball go to?

**Read the evidential status before the numbers.** The completion model next door
(`pass_completion.py`) predicts something that was actually observed. This does not. Which
team-mate a player *should* have picked is unknowable, and only the option actually taken has an
outcome, so everything here is either (a) imitation -- did we predict the pass a World Cup player
really made -- or (b) a value estimate against a reward function this project invented. Those two
are reported separately and they are not the same claim.

Two limits are structural and are stated at every call site rather than in a footnote:

* **The chosen action is identifiable for only 53.4% of decisions.** The freeze frame is taken at
  ball release and the receiver moves during flight, so for nearly half the passes we cannot say
  which candidate was taken. Training and imitation scoring use that subset; the value estimate
  uses all of it. `scripts/measure_360_coverage.py` is where the number comes from.
* **The action space averages 3.5 candidates**, not the ten a full frame would give, because 360
  is partial and the radius is 20 m. Uniform random already scores ~29%, so any accuracy figure
  has to be read against B3 rather than against zero.

**A conditional logit, deliberately.** The choice set varies in size from decision to decision,
which is exactly what a conditional (McFadden) logit is for: score each candidate with the same
linear function of its own features, then softmax over whichever candidates happen to be visible.
No embedding of player identity exists to learn -- 360 objects are anonymous -- so the capacity a
network would add has nothing to attach to. `torch` is deliberately not imported.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

MAX_ITERATIONS = 300
LEARNING_RATE = 0.5
L2_PENALTY = 1e-4

# Deterministic policies (B0, B1) put probability 1 on one candidate and 0 on the rest, which makes
# an importance ratio either 0 or a division by zero, and makes log-loss infinite. Blending 5% of a
# uniform policy in keeps every action reachable. It is a real change to the policy being scored,
# not a numerical fudge, so it is named, defaulted once, and reported.
EPSILON = 0.05

DECISION_KEYS: tuple[str, ...] = ("game_id", "original_event_id")


def decision_codes(frame: pd.DataFrame, keys: tuple[str, ...] = DECISION_KEYS) -> np.ndarray:
    """Contiguous integer id per decision, for grouped softmax and grouped metrics.

    Keyed on `(game_id, original_event_id)` rather than the event id alone. StatsBomb event uuids
    are unique in practice, but a code that silently merges two decisions would show up as a
    softmax over the union of two choice sets -- a bug that produces plausible probabilities.
    """
    missing = [k for k in keys if k not in frame.columns]
    if missing:
        raise KeyError(f"decision keys missing from the candidate table: {missing}")
    codes, _ = pd.factorize(pd.MultiIndex.from_frame(frame[list(keys)]))
    return codes.astype(np.int64)


def grouped_softmax(utilities: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """Softmax within each decision. Row-aligned with `utilities`.

    The per-group max subtraction is not optional: utilities are unbounded, and `exp` of a large
    positive overflows to `inf`, which becomes `nan` after the division rather than the 1.0 the
    maths says.
    """
    n_groups = int(codes.max()) + 1 if len(codes) else 0
    if not len(codes):
        return np.zeros(0)
    highest = np.full(n_groups, -np.inf)
    np.maximum.at(highest, codes, utilities)
    exponentiated = np.exp(utilities - highest[codes])
    totals = np.bincount(codes, weights=exponentiated, minlength=n_groups)
    return exponentiated / totals[codes]


def smooth(probabilities: np.ndarray, codes: np.ndarray, epsilon: float = EPSILON) -> np.ndarray:
    """Blend `epsilon` of a uniform policy in, so no action has probability exactly zero."""
    if epsilon <= 0.0:
        return probabilities
    sizes = np.bincount(codes, minlength=int(codes.max()) + 1)[codes]
    return (1.0 - epsilon) * probabilities + epsilon / sizes


@dataclass
class PolicyModel:
    """Conditional logit weights plus the standardiser they were fitted with.

    The scaler travels with the weights for the same reason it does in `CompletionModel`: it must
    be fitted on the training fold only, or the test fold's distribution leaks into the features.

    There is no intercept. A constant shifts every candidate in a decision equally and cancels in
    the softmax, so fitting one would be fitting an unidentifiable parameter.
    """

    weights: np.ndarray
    mean: np.ndarray
    std: np.ndarray
    feature_names: tuple[str, ...]

    def utilities(self, frame: pd.DataFrame) -> np.ndarray:
        matrix = frame[list(self.feature_names)].to_numpy(dtype=float)
        return ((matrix - self.mean) / self.std) @ self.weights

    def predict_proba(self, frame: pd.DataFrame, codes: np.ndarray | None = None) -> np.ndarray:
        codes = decision_codes(frame) if codes is None else codes
        return grouped_softmax(self.utilities(frame), codes)


def fit_policy_model(
    train: pd.DataFrame,
    feature_names: tuple[str, ...],
    chosen_column: str = "chosen",
    known_column: str = "chosen_known",
    iterations: int = MAX_ITERATIONS,
    learning_rate: float = LEARNING_RATE,
    l2: float = L2_PENALTY,
    seed: int = 0,
) -> PolicyModel:
    """Full-batch gradient descent on the conditional-logit log-likelihood.

    **Fitted only on decisions whose taken action is identifiable.** Where `chosen_known` is 0 the
    frame does not tell us which candidate got the ball, so the decision carries no target; keeping
    those rows with an all-zero `chosen` would teach the model that every option was wrong.

    The standardiser is fitted on the *retained* rows for the same reason, and the gradient is
    averaged over decisions rather than rows so that a decision with seven visible team-mates does
    not count seven times as much as one with two.
    """
    usable = train[train[known_column] == 1]
    if usable.empty:
        raise ValueError(
            f"no rows with {known_column}=1 in the training fold; the chosen action is never "
            "identifiable, so there is nothing to imitate"
        )
    codes = decision_codes(usable)
    n_groups = int(codes.max()) + 1

    matrix = usable[list(feature_names)].to_numpy(dtype=float)
    target = usable[chosen_column].to_numpy(dtype=float)

    mean = matrix.mean(axis=0)
    std = matrix.std(axis=0)
    std[std < 1e-9] = 1.0
    scaled = (matrix - mean) / std

    rng = np.random.default_rng(seed)
    weights = rng.normal(scale=0.01, size=scaled.shape[1])

    for _ in range(iterations):
        probabilities = grouped_softmax(scaled @ weights, codes)
        gradient = scaled.T @ (probabilities - target) / n_groups
        weights -= learning_rate * (gradient + l2 * weights)

    log.info(
        "policy fitted on %d decisions (%d candidate rows) over %d features",
        n_groups,
        len(usable),
        len(feature_names),
    )
    return PolicyModel(weights=weights, mean=mean, std=std, feature_names=tuple(feature_names))


# --------------------------------------------------------------------------------------
# Baselines. Deterministic ones are returned already smoothed, because an unsmoothed
# zero makes both the log-loss and the importance ratio undefined.
# --------------------------------------------------------------------------------------


def _one_hot_argmin(values: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """Indicator on the row with the smallest value in each decision, ties to the first."""
    n_groups = int(codes.max()) + 1
    best = np.full(n_groups, np.inf)
    np.minimum.at(best, codes, values)
    winner = values == best[codes]
    # A tie would put mass on two candidates and stop the rows summing to 1 per decision, so keep
    # the first winner only.
    seen = np.zeros(n_groups, dtype=bool)
    out = np.zeros(len(values))
    for index in np.flatnonzero(winner):
        group = codes[index]
        if not seen[group]:
            seen[group] = True
            out[index] = 1.0
    return out


def baseline_nearest(frame: pd.DataFrame, codes: np.ndarray, epsilon: float = EPSILON) -> np.ndarray:
    """B0 -- pass to the closest visible team-mate.

    The safest thing a player can do, and the floor a learned policy has to clear to have learned
    anything about football rather than about distance.
    """
    return smooth(_one_hot_argmin(frame["pass_length"].to_numpy(dtype=float), codes), codes, epsilon)


def baseline_most_advanced(
    frame: pd.DataFrame, codes: np.ndarray, epsilon: float = EPSILON
) -> np.ndarray:
    """B1 -- pass to the team-mate furthest up the pitch.

    The opposite prior to B0 and the one xT rewards, which makes it the harder baseline for any
    model scored on a threat-based value function.
    """
    return smooth(
        _one_hot_argmin(-frame["end_x"].to_numpy(dtype=float), codes), codes, epsilon
    )


def baseline_uniform(frame: pd.DataFrame, codes: np.ndarray) -> np.ndarray:
    """B3 -- uniform over visible team-mates.

    With 3.5 candidates per decision this scores ~29% top-1 by construction, which is the number
    every accuracy figure in this module has to be read against.
    """
    sizes = np.bincount(codes, minlength=int(codes.max()) + 1)[codes]
    return 1.0 / sizes


def baseline_played(
    frame: pd.DataFrame, codes: np.ndarray, epsilon: float = EPSILON
) -> np.ndarray:
    """B2 -- the pass the human actually played.

    **Pre-declared as uninformative and reported for context only.** The reward this module scores
    policies on is our own model, so "the agent beats the human" would mean "the agent scores
    higher on a value function we wrote", which is not evidence about football. It is included
    because leaving it out would hide how the learned policy compares to the behaviour it imitates,
    not because beating it would be a result.
    """
    return smooth(frame["chosen"].to_numpy(dtype=float), codes, epsilon)


# --------------------------------------------------------------------------------------
# Reward, and the metrics for the two claims
# --------------------------------------------------------------------------------------


def candidate_reward(
    frame: pd.DataFrame,
    completion: np.ndarray,
    xt_start_column: str,
    xt_end_column: str,
) -> np.ndarray:
    """`P(complete) x xT(end) - xT(start)` for every candidate.

    Computed identically for the played action and the counterfactual ones. That symmetry is
    deliberate and it is what makes the off-policy machinery collapse (see `eval/off_policy.py`):
    the played pass in this table always completed, so scoring it with an observed 1.0 while
    discounting its alternatives by a modelled probability would flatter the human policy by
    construction. The honest version pays for that by having no observed reward at all.
    """
    xt_start = frame[xt_start_column].to_numpy(dtype=float)
    xt_end = frame[xt_end_column].to_numpy(dtype=float)
    return completion * xt_end - xt_start


def decision_hits(probabilities: np.ndarray, chosen: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """Per-decision credit for predicting the action actually taken, ties shared.

    **A tie gets `1/k`, not 1.** Counting a decision as a hit whenever the played action is merely
    *among* the highest-scoring candidates makes the uniform policy score 100%, because under B3
    every candidate ties for the top -- an obviously impossible number that nonetheless looks like
    a strong result if the baseline row is not read. Fractional credit gives B3 the `1/n` it
    deserves and leaves a policy with a strict argmax unaffected.

    Returned per decision rather than already averaged so the bootstrap can resample these by match.
    """
    n_groups = int(codes.max()) + 1
    best = np.full(n_groups, -np.inf)
    np.maximum.at(best, codes, probabilities)
    winners = probabilities == best[codes]
    n_winners = np.bincount(codes, weights=winners.astype(float), minlength=n_groups)
    n_correct = np.bincount(
        codes, weights=(winners & (chosen == 1)).astype(float), minlength=n_groups
    )
    return n_correct / np.maximum(n_winners, 1.0)


def top1_accuracy(probabilities: np.ndarray, chosen: np.ndarray, codes: np.ndarray) -> float:
    """Mean per-decision credit. Scored over decisions, not rows.

    Only decisions with an identifiable choice can contribute, so the caller must filter first --
    silently including the rest would divide by a denominator containing decisions no policy could
    have got right.
    """
    return float(decision_hits(probabilities, chosen, codes).mean())


def decision_log_loss(probabilities: np.ndarray, chosen: np.ndarray, codes: np.ndarray) -> float:
    """Negative log probability the policy assigned to the action actually taken, per decision."""
    picked = chosen == 1
    n_groups = int(codes.max()) + 1
    losses = np.zeros(n_groups)
    np.add.at(losses, codes[picked], -np.log(np.clip(probabilities[picked], 1e-12, 1.0)))
    return float(losses.mean())


def choice_score(
    probabilities: np.ndarray, chosen: np.ndarray, codes: np.ndarray
) -> dict[str, float]:
    return {
        "top1_accuracy": round(top1_accuracy(probabilities, chosen, codes), 5),
        "decision_log_loss": round(decision_log_loss(probabilities, chosen, codes), 5),
    }
