"""Off-policy value estimation for Module 5's pass-choice layer -- and where it stops working.

Estimating what a policy *would* have scored, from decisions logged under a different policy, is
the standard contextual-bandit problem. This module implements the standard answers -- SNIPS, the
doubly-robust estimator, effective sample size, weight clipping -- and then documents the two
reasons they carry less here than the formulas suggest. Both were pre-registered before any number
was produced, so neither is an excuse written after the fact.

**1. Behaviour propensities are not observed.** These are human decisions with no logged action
distribution, so the denominator of every importance ratio is *estimated* by a model fitted here.
Plain IPS is unbiased only when the propensities are the true ones; with estimated propensities it
is biased, and the bias has no sign we can bound. Nothing in this module returns a bare IPS
number, and every estimate is reported next to the effective sample size that says how much of the
data actually informed it.

**2. The reward is known for every action, not just the taken one.** Module 5's reward is
`P(complete) x xT(end) - xT(start)`, a function this project fitted, evaluable at any candidate.
That is unusual and it is fatal to the whole apparatus: importance sampling exists to recover the
reward of actions we did **not** observe, and here there are none. The doubly-robust residual
`r_i - Q(s_i, a_i)` is then exactly zero and DR collapses onto the direct method, algebraically,
on every dataset. `doubly_robust` returns that residual so the collapse is visible in the output
rather than asserted in a docstring -- and it is the module's actual finding about off-policy
evaluation, not a bug to route around.

What survives all of that is imitation accuracy, which is scored in `models/pass_policy.py`
against a label that really was observed. That is the policy layer's honest claim; this file
quantifies the other one and marks it circular.
"""

from __future__ import annotations

import logging

import numpy as np

log = logging.getLogger(__name__)

# Ratios above this are truncated. A single decision the behaviour model thought was near-impossible
# otherwise dominates the mean, turning the estimate into a report about one pass. 10.0 trades a
# known downward bias for a variance that does not swamp the signal; the clipped share is returned
# so the size of that trade is always visible.
WEIGHT_CLIP = 10.0


def importance_weights(
    target: np.ndarray, behaviour: np.ndarray, clip: float | None = WEIGHT_CLIP
) -> tuple[np.ndarray, float]:
    """Per-decision ratio `pi_e(a|s) / pi_b(a|s)`, optionally truncated.

    Returns `(weights, clipped_share)`. The behaviour probabilities are floored rather than
    allowed to be zero: a zero denominator means the behaviour model assigned no mass to an action
    a human demonstrably took, which is a statement about the model, not about the action.
    """
    ratios = np.asarray(target, dtype=float) / np.clip(np.asarray(behaviour, dtype=float), 1e-12, None)
    if clip is None:
        return ratios, 0.0
    clipped_share = float(np.mean(ratios > clip))
    return np.minimum(ratios, clip), clipped_share


def effective_sample_size(weights: np.ndarray) -> float:
    """Kish's ESS, `(sum w)^2 / sum w^2` -- how many decisions the estimate really rests on.

    Reported next to every estimate because it is the number that says whether an interval means
    anything. An ESS of 400 out of 12,000 decisions is not a 12,000-sample result no matter what
    the confidence interval says, and a target policy far from the behaviour policy always drives
    it down.
    """
    weights = np.asarray(weights, dtype=float)
    total = float(weights.sum())
    if total <= 0.0:
        return 0.0
    return total**2 / float(np.sum(weights**2))


def direct_method(target_probabilities: np.ndarray, rewards: np.ndarray, codes: np.ndarray) -> float:
    """`E_s[ sum_a pi_e(a|s) Q(s, a) ]` -- the value under the fitted reward model.

    Exact rather than estimated, because `Q` here is computable for every candidate. This is the
    honest name for what Module 5's value column is: a comparison of policies on a value function
    this project wrote, which is why it may never be presented as "the agent plays better".
    """
    n_groups = int(codes.max()) + 1
    per_decision = np.bincount(
        codes, weights=np.asarray(target_probabilities) * np.asarray(rewards), minlength=n_groups
    )
    return float(per_decision.mean())


def direct_method_on(
    target_probabilities: np.ndarray, rewards: np.ndarray, codes: np.ndarray, keep: np.ndarray
) -> float:
    """`direct_method` averaged over the decisions flagged in `keep` (one flag per decision)."""
    per_decision = np.bincount(
        codes, weights=np.asarray(target_probabilities) * np.asarray(rewards), minlength=len(keep)
    )
    return float(per_decision[keep].mean()) if keep.any() else float("nan")


def snips(rewards: np.ndarray, weights: np.ndarray) -> float:
    """Self-normalised IPS: `sum(w r) / sum(w)`.

    Self-normalised rather than plain IPS because the weights do not average to 1 once they are
    estimated and clipped, and dividing by `n` then scales the whole estimate by whatever that
    average happened to be. SNIPS is biased too, but its bias shrinks with sample size and it
    cannot return a value outside the range of the observed rewards -- plain IPS can, and does.
    """
    total = float(np.sum(weights))
    if total <= 0.0:
        return float("nan")
    return float(np.sum(np.asarray(weights) * np.asarray(rewards)) / total)


def doubly_robust(
    target_probabilities: np.ndarray,
    rewards: np.ndarray,
    codes: np.ndarray,
    taken: np.ndarray,
    observed_reward: np.ndarray,
    weights: np.ndarray,
) -> dict[str, float]:
    """`E[ V_DM(s) + w (r - Q(s, a)) ]`, with the residual term reported separately.

    `taken` is a boolean mask over rows marking the logged action; `observed_reward` and `weights`
    are per-decision, ordered by decision code. The residual is returned because in this project it
    is identically zero -- `observed_reward` is `Q` evaluated at the taken action -- and an
    estimator silently equal to the direct method should say so in its output rather than look like
    an independent second opinion.
    """
    n_groups = int(codes.max()) + 1
    value_per_decision = np.bincount(
        codes, weights=np.asarray(target_probabilities) * np.asarray(rewards), minlength=n_groups
    )
    q_taken = np.bincount(
        codes, weights=np.where(taken, np.asarray(rewards), 0.0), minlength=n_groups
    )
    residual = np.asarray(weights) * (np.asarray(observed_reward) - q_taken)
    return {
        "dr_value": round(float((value_per_decision + residual).mean()), 6),
        "dm_value": round(float(value_per_decision.mean()), 6),
        "residual_mean": round(float(residual.mean()), 9),
        "residual_max_abs": round(float(np.abs(residual).max()) if len(residual) else 0.0, 9),
    }


def evaluate_policy(
    name: str,
    target_probabilities: np.ndarray,
    behaviour_probabilities: np.ndarray,
    rewards: np.ndarray,
    codes: np.ndarray,
    taken: np.ndarray,
    clip: float | None = WEIGHT_CLIP,
) -> dict[str, float]:
    """Every estimate for one target policy, with ESS attached to all of them.

    Only decisions whose taken action is identifiable can contribute a weight, so the caller passes
    a `taken` mask that is already restricted to those; `n_weighted` reports how many that was, and
    it will be roughly half of `n_decisions` for the reasons `pass_policy` documents.
    """
    n_groups = int(codes.max()) + 1
    taken = np.asarray(taken, dtype=bool)

    # Per-decision quantities, ordered by code. Decisions with no identifiable action contribute a
    # zero weight and therefore drop out of SNIPS without distorting it.
    target_taken = np.bincount(codes, weights=np.where(taken, target_probabilities, 0.0), minlength=n_groups)
    behaviour_taken = np.bincount(codes, weights=np.where(taken, behaviour_probabilities, 0.0), minlength=n_groups)
    observed = np.bincount(codes, weights=np.where(taken, rewards, 0.0), minlength=n_groups)
    identifiable = np.bincount(codes, weights=taken.astype(float), minlength=n_groups) > 0

    weights, clipped_share = importance_weights(target_taken, behaviour_taken, clip=clip)
    weights = np.where(identifiable, weights, 0.0)

    out = {
        "policy": name,
        "n_decisions": int(n_groups),
        "n_weighted": int(identifiable.sum()),
        "dm_value": round(direct_method(target_probabilities, rewards, codes), 6),
        # The only column on which the played (human) policy is comparable: where the choice is not
        # identifiable its probabilities do not sum to one, and those decisions count as near zero.
        "dm_value_identifiable": round(
            direct_method_on(target_probabilities, rewards, codes, identifiable), 6
        ),
        "snips_value": round(snips(observed, weights), 6),
        "ess": round(effective_sample_size(weights), 1),
        "ess_share": round(
            effective_sample_size(weights) / max(int(identifiable.sum()), 1), 4
        ),
        "clipped_share": round(clipped_share, 4),
        "mean_weight": round(float(weights[identifiable].mean()) if identifiable.any() else 0.0, 4),
    }
    out.update(
        doubly_robust(target_probabilities, rewards, codes, taken, observed, weights)
    )
    return out
