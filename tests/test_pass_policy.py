"""The pass-choice policy: grouped softmax, conditional-logit fit, and the baselines.

The invariants worth pinning are the ones a plausible-looking bug would not disturb. A softmax
that normalises over the wrong group still returns numbers in [0, 1]; a fit that counts rows
instead of decisions still converges; a deterministic baseline that returns a hard 0 still looks
fine until an importance ratio divides by it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tacticalgraph.models.pass_policy import (
    EPSILON,
    PolicyModel,
    baseline_most_advanced,
    baseline_nearest,
    baseline_played,
    baseline_uniform,
    candidate_reward,
    decision_codes,
    decision_hits,
    decision_log_loss,
    fit_policy_model,
    grouped_softmax,
    smooth,
    top1_accuracy,
)


def _candidates() -> pd.DataFrame:
    """Two decisions, three candidates then two. Deliberately unequal so a bug that assumes a
    fixed choice-set size shows up as a shape error rather than a wrong number."""
    return pd.DataFrame(
        {
            "game_id": [1, 1, 1, 1, 1],
            "original_event_id": ["a", "a", "a", "b", "b"],
            "candidate_index": [0, 1, 2, 0, 1],
            "pass_length": [5.0, 12.0, 20.0, 9.0, 3.0],
            "end_x": [50.0, 70.0, 90.0, 40.0, 30.0],
            "chosen": [0, 1, 0, 1, 0],
            "chosen_known": [1, 1, 1, 1, 1],
            "xt_start_group_stage": [0.01, 0.01, 0.01, 0.02, 0.02],
            "xt_end_group_stage": [0.02, 0.05, 0.09, 0.03, 0.01],
        }
    )


def test_grouped_softmax_normalises_within_each_decision_not_across_them():
    frame = _candidates()
    codes = decision_codes(frame)
    probabilities = grouped_softmax(np.array([1.0, 2.0, 3.0, 0.5, 0.5]), codes)
    totals = np.bincount(codes, weights=probabilities)
    assert totals == pytest.approx([1.0, 1.0])
    # The two-candidate decision has equal utilities, so it must split exactly in half. A softmax
    # normalised over all five rows would give these ~0.09 instead.
    assert probabilities[3] == pytest.approx(0.5)
    assert probabilities[4] == pytest.approx(0.5)


def test_grouped_softmax_survives_utilities_that_would_overflow_exp():
    codes = np.array([0, 0])
    probabilities = grouped_softmax(np.array([1000.0, 999.0]), codes)
    assert np.isfinite(probabilities).all()
    assert probabilities.sum() == pytest.approx(1.0)
    assert probabilities[0] > probabilities[1]


def test_decision_codes_separate_identical_event_ids_in_different_games():
    frame = pd.DataFrame(
        {"game_id": [1, 1, 2, 2], "original_event_id": ["a", "a", "a", "a"]}
    )
    codes = decision_codes(frame)
    assert codes[0] == codes[1]
    assert codes[2] == codes[3]
    assert codes[0] != codes[2]


def test_decision_codes_reject_a_table_without_the_keys():
    with pytest.raises(KeyError, match="decision keys missing"):
        decision_codes(pd.DataFrame({"pass_length": [1.0]}))


def test_uniform_baseline_is_one_over_the_choice_set_size():
    frame = _candidates()
    codes = decision_codes(frame)
    probabilities = baseline_uniform(frame, codes)
    assert probabilities[:3] == pytest.approx([1 / 3, 1 / 3, 1 / 3])
    assert probabilities[3:] == pytest.approx([0.5, 0.5])


def test_nearest_and_most_advanced_pick_different_candidates():
    """If these agreed on this fixture the fixture would not be testing anything."""
    frame = _candidates()
    codes = decision_codes(frame)
    nearest = baseline_nearest(frame, codes, epsilon=0.0)
    advanced = baseline_most_advanced(frame, codes, epsilon=0.0)
    assert np.argmax(nearest[:3]) == 0  # pass_length 5.0
    assert np.argmax(advanced[:3]) == 2  # end_x 90.0


def test_deterministic_baselines_never_return_a_hard_zero():
    """An unsmoothed 0 makes log-loss infinite and an importance ratio a division by zero, and
    both failures surface far from here."""
    frame = _candidates()
    codes = decision_codes(frame)
    for probabilities in (
        baseline_nearest(frame, codes),
        baseline_most_advanced(frame, codes),
        baseline_played(frame, codes),
    ):
        assert (probabilities > 0).all()
        assert np.bincount(codes, weights=probabilities) == pytest.approx([1.0, 1.0])


def test_smoothing_moves_mass_toward_uniform_by_exactly_epsilon():
    codes = np.array([0, 0])
    smoothed = smooth(np.array([1.0, 0.0]), codes, epsilon=EPSILON)
    assert smoothed[0] == pytest.approx(1.0 - EPSILON + EPSILON / 2)
    assert smoothed[1] == pytest.approx(EPSILON / 2)


def test_a_tie_still_sums_to_one_per_decision():
    """Two candidates at the same distance must not both get probability 1."""
    frame = _candidates()
    frame.loc[1, "pass_length"] = 5.0  # tie with row 0
    codes = decision_codes(frame)
    probabilities = baseline_nearest(frame, codes, epsilon=0.0)
    assert np.bincount(codes, weights=probabilities) == pytest.approx([1.0, 1.0])


def test_fit_recovers_a_signal_planted_in_one_feature():
    """The chosen candidate is always the one with the largest `end_x`, so the fitted weight on
    `end_x` must be positive and the policy must agree with `most_advanced`."""
    rng = np.random.default_rng(0)
    rows = []
    for decision in range(200):
        n = rng.integers(2, 5)
        xs = rng.uniform(0, 105, size=n)
        for index, x in enumerate(xs):
            rows.append(
                {
                    "game_id": 1,
                    "original_event_id": str(decision),
                    "pass_length": float(rng.uniform(1, 20)),
                    "end_x": float(x),
                    "chosen": int(x == xs.max()),
                    "chosen_known": 1,
                }
            )
    frame = pd.DataFrame(rows)
    model = fit_policy_model(frame, ("pass_length", "end_x"), iterations=400)
    assert model.weights[1] > 0
    assert abs(model.weights[0]) < model.weights[1]

    codes = decision_codes(frame)
    accuracy = top1_accuracy(model.predict_proba(frame, codes), frame["chosen"].to_numpy(), codes)
    assert accuracy > 0.9


def test_fit_ignores_decisions_whose_chosen_action_is_unknown():
    """Keeping them with an all-zero `chosen` teaches the model every option was wrong."""
    frame = _candidates()
    frame["chosen_known"] = [1, 1, 1, 0, 0]
    frame.loc[3:4, "chosen"] = 0
    model = fit_policy_model(frame, ("pass_length", "end_x"), iterations=50)

    only_known = fit_policy_model(
        frame[frame["chosen_known"] == 1], ("pass_length", "end_x"), iterations=50
    )
    assert model.weights == pytest.approx(only_known.weights)


def test_fit_raises_when_nothing_is_identifiable():
    frame = _candidates()
    frame["chosen_known"] = 0
    with pytest.raises(ValueError, match="nothing to imitate"):
        fit_policy_model(frame, ("pass_length",))


def test_policy_model_has_no_intercept_to_fit():
    """A constant shifts every candidate in a decision equally and cancels in the softmax."""
    frame = _candidates()
    codes = decision_codes(frame)
    model = PolicyModel(
        weights=np.array([1.0]), mean=np.array([0.0]), std=np.array([1.0]),
        feature_names=("end_x",),
    )
    shifted = frame.assign(end_x=frame["end_x"] + 1000.0)
    assert model.predict_proba(frame, codes) == pytest.approx(model.predict_proba(shifted, codes))


def test_top1_accuracy_is_scored_per_decision_not_per_row():
    frame = _candidates()
    codes = decision_codes(frame)
    # A policy that gets decision 'a' right and decision 'b' wrong is 50%, not 3/5 or 2/5.
    probabilities = np.array([0.1, 0.8, 0.1, 0.2, 0.8])
    assert top1_accuracy(probabilities, frame["chosen"].to_numpy(), codes) == pytest.approx(0.5)


def test_decision_log_loss_is_the_negative_log_of_the_taken_action():
    codes = np.array([0, 0])
    chosen = np.array([1.0, 0.0])
    assert decision_log_loss(np.array([0.25, 0.75]), chosen, codes) == pytest.approx(-np.log(0.25))


def test_reward_is_completion_weighted_threat_gain():
    frame = _candidates()
    completion = np.full(len(frame), 0.5)
    reward = candidate_reward(frame, completion, "xt_start_group_stage", "xt_end_group_stage")
    assert reward[0] == pytest.approx(0.5 * 0.02 - 0.01)
    # A pass that cannot complete is worth exactly minus the threat given up by not keeping it.
    zero = candidate_reward(frame, np.zeros(len(frame)), "xt_start_group_stage", "xt_end_group_stage")
    assert zero == pytest.approx(-frame["xt_start_group_stage"].to_numpy())


def test_a_tied_policy_gets_fractional_credit_not_a_free_hit():
    """The bug this pins made B3 uniform score 100% top-1.

    Under a uniform policy every candidate ties for the highest probability, so "is the played
    action among the argmax" is trivially true. That is not a prediction, and 1.0 would sit in the
    baseline row of the results table looking like an unbeatable reference.
    """
    frame = _candidates()
    codes = decision_codes(frame)
    uniform = baseline_uniform(frame, codes)
    chosen = frame["chosen"].to_numpy(dtype=float)
    # decision 'a' has three candidates -> 1/3, decision 'b' has two -> 1/2. Mean 5/12.
    assert decision_hits(uniform, chosen, codes) == pytest.approx([1 / 3, 1 / 2])
    assert top1_accuracy(uniform, chosen, codes) == pytest.approx(5 / 12)


def test_a_strict_argmax_is_unaffected_by_the_tie_rule():
    frame = _candidates()
    codes = decision_codes(frame)
    chosen = frame["chosen"].to_numpy(dtype=float)
    strict = np.array([0.1, 0.8, 0.1, 0.9, 0.1])
    assert decision_hits(strict, chosen, codes) == pytest.approx([1.0, 1.0])
