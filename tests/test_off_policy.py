"""Off-policy estimators, and the specific ways they mislead on this data.

Two of these tests exist to pin behaviour that is *not* a bug but reads like one: the
doubly-robust estimator returning exactly the direct method, and the effective sample size
collapsing to near 1 when the target policy disagrees with the behaviour policy. Both are
properties of the setup rather than of the code, and both must stay visible in the output.
"""

from __future__ import annotations

import numpy as np
import pytest

from tacticalgraph.eval.off_policy import (
    WEIGHT_CLIP,
    direct_method,
    doubly_robust,
    effective_sample_size,
    evaluate_policy,
    importance_weights,
    snips,
)


def test_effective_sample_size_of_equal_weights_is_the_sample_size():
    assert effective_sample_size(np.ones(50)) == pytest.approx(50.0)


def test_effective_sample_size_collapses_when_one_decision_dominates():
    """The number that says an estimate rests on one pass rather than on a thousand."""
    weights = np.concatenate([[1000.0], np.full(999, 1e-3)])
    assert effective_sample_size(weights) < 2.0


def test_effective_sample_size_of_nothing_is_zero_not_a_nan():
    assert effective_sample_size(np.zeros(10)) == 0.0


def test_importance_weights_are_one_when_the_policies_agree():
    probabilities = np.array([0.2, 0.5, 0.3])
    weights, clipped = importance_weights(probabilities, probabilities)
    assert weights == pytest.approx(np.ones(3))
    assert clipped == 0.0


def test_importance_weights_are_truncated_and_report_how_often():
    weights, clipped = importance_weights(np.array([1.0, 1.0]), np.array([0.5, 1e-6]))
    assert weights[0] == pytest.approx(2.0)
    assert weights[1] == pytest.approx(WEIGHT_CLIP)
    assert clipped == pytest.approx(0.5)


def test_a_zero_behaviour_probability_does_not_divide_by_zero():
    """It means the behaviour model gave no mass to an action a human demonstrably took, which is
    a statement about the model and must not become an inf."""
    weights, _ = importance_weights(np.array([1.0]), np.array([0.0]))
    assert np.isfinite(weights).all()


def test_snips_cannot_return_a_value_outside_the_observed_reward_range():
    """The property that makes it preferable to plain IPS here: no amount of weight distortion
    invents a reward nobody received."""
    rng = np.random.default_rng(0)
    rewards = rng.uniform(-0.05, 0.20, size=500)
    weights = rng.exponential(scale=3.0, size=500)
    assert rewards.min() <= snips(rewards, weights) <= rewards.max()


def test_snips_of_zero_weights_is_nan_rather_than_a_silent_zero():
    assert np.isnan(snips(np.ones(3), np.zeros(3)))


def test_direct_method_is_the_probability_weighted_reward_per_decision():
    codes = np.array([0, 0, 1, 1])
    probabilities = np.array([0.25, 0.75, 0.5, 0.5])
    rewards = np.array([0.0, 1.0, 2.0, 4.0])
    # decision 0 -> 0.75, decision 1 -> 3.0, mean 1.875
    assert direct_method(probabilities, rewards, codes) == pytest.approx(1.875)


def test_doubly_robust_collapses_onto_the_direct_method_when_the_reward_is_modelled():
    """The finding this module exists to make visible.

    Module 5's reward is computable for every candidate, so the observed reward *is* Q at the
    taken action, the residual is identically zero, and DR is the direct method wearing a
    different name. An estimator silently equal to another must say so in its output.
    """
    codes = np.array([0, 0, 1, 1])
    probabilities = np.array([0.3, 0.7, 0.6, 0.4])
    rewards = np.array([0.1, 0.2, 0.05, 0.15])
    taken = np.array([False, True, True, False])
    observed = np.array([0.2, 0.05])  # exactly Q at the taken action, per decision
    result = doubly_robust(probabilities, rewards, codes, taken, observed, np.ones(2))
    assert result["residual_max_abs"] == 0.0
    assert result["dr_value"] == pytest.approx(result["dm_value"])


def test_doubly_robust_does_correct_when_the_observed_reward_differs():
    """The general implementation has to be right even though this project never exercises it --
    otherwise the collapse above would be proving nothing."""
    codes = np.array([0, 0])
    probabilities = np.array([0.5, 0.5])
    rewards = np.array([0.0, 0.0])
    taken = np.array([False, True])
    result = doubly_robust(probabilities, rewards, codes, taken, np.array([1.0]), np.array([2.0]))
    assert result["residual_max_abs"] == pytest.approx(2.0)
    assert result["dr_value"] == pytest.approx(2.0)
    assert result["dm_value"] == pytest.approx(0.0)


def test_evaluate_policy_ignores_decisions_with_no_identifiable_action():
    """They cannot contribute a weight, and counting them would divide the ESS by a denominator
    containing decisions no policy could have been scored on."""
    codes = np.array([0, 0, 1, 1])
    probabilities = np.array([0.5, 0.5, 0.5, 0.5])
    rewards = np.array([0.1, 0.1, 0.1, 0.1])
    taken = np.array([False, True, False, False])  # decision 1 has no identifiable action
    out = evaluate_policy("t", probabilities, probabilities, rewards, codes, taken)
    assert out["n_decisions"] == 2
    assert out["n_weighted"] == 1
    assert out["ess"] == pytest.approx(1.0)


def test_evaluating_the_behaviour_policy_against_itself_gives_unit_weights():
    """The sanity check that the plumbing is wired the right way round."""
    rng = np.random.default_rng(1)
    codes = np.repeat(np.arange(100), 3)
    utilities = rng.normal(size=300)
    exponentiated = np.exp(utilities)
    totals = np.bincount(codes, weights=exponentiated)
    probabilities = exponentiated / totals[codes]
    taken = np.zeros(300, dtype=bool)
    taken[np.arange(0, 300, 3)] = True

    out = evaluate_policy("self", probabilities, probabilities, rng.uniform(size=300), codes, taken)
    assert out["mean_weight"] == pytest.approx(1.0)
    assert out["ess"] == pytest.approx(100.0)
    assert out["clipped_share"] == 0.0


def test_the_played_policy_is_compared_only_where_its_choice_is_known():
    """Where the choice is unknown the played policy holds only the smoothing mass, so averaging
    over every decision drags it toward zero."""
    codes = np.array([0, 0, 1, 1])
    played = np.array([0.975, 0.025, 0.025, 0.025])  # decision 1: no identifiable choice
    rewards = np.ones(4)
    taken = np.array([True, False, False, False])
    out = evaluate_policy("B2", played, np.full(4, 0.5), rewards, codes, taken)
    assert out["dm_value_identifiable"] == pytest.approx(1.0)
    assert out["dm_value"] == pytest.approx(0.525)
