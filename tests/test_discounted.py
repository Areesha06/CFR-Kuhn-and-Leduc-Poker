"""Tests for DCFR, HS-DCFR, PCFR+, LAD-CFR and GAD-CFR."""

import math

import numpy as np
import pyspiel
import pytest
from open_spiel.python.algorithms import discounted_cfr

from eval.exploitability import exploitability, expected_value
from games.kuhn import Kuhn
from games.openspiel_wrapper import kuhn_os, leduc_os
from solvers.discounted import (
    DCFRTable,
    GADCFRTable,
    HSDCFRTable,
    LADCFRTable,
    alternating_iteration,
    discount_factor,
)
from solvers.pcfr_plus import PCFRPlusTable
from solvers.registry import LABELS, make_solver, own_average_kind
from solvers.tree import build_tree


# ---------------------------------------------------------------- helpers
def openspiel_states(game):
    """Every decision state of an OpenSpiel game."""
    states = []

    def walk(state):
        if state.is_terminal():
            return
        if state.is_chance_node():
            for action, _ in state.chance_outcomes():
                walk(state.child(action))
            return
        states.append(state)
        for action in state.legal_actions():
            walk(state.child(action))

    walk(game.new_initial_state())
    return states


def max_policy_difference(our_policy, os_policy, states):
    worst = 0.0
    for state in states:
        key = state.information_state_string()
        probs = os_policy.action_probabilities(state)
        theirs = np.array([probs[a] for a in state.legal_actions()])
        worst = max(worst, np.abs(theirs - our_policy[key]).max())
    return worst


# ---------------------------------------------------------------- formulas
def test_discount_factor_values():
    assert discount_factor(1, 1.5) == pytest.approx(0.5)
    assert discount_factor(4, 1.0) == pytest.approx(4 / 5)
    assert discount_factor(2, -1.0) == pytest.approx(0.5 / 1.5)
    # No old regret on the first iteration: no 0 ** negative error.
    assert discount_factor(0, -3.0) == 0.0


def test_hand_worked_dcfr_update():
    table = DCFRTable(alpha=1.5, beta=0.0, gamma=2.0)
    key = "I"
    # Iteration 1: R = [2, -2].
    table.begin_iteration()
    table.strategy(key, 2)
    table.add(key, np.array([2.0, -2.0]), own_reach=1.0, sigma=np.array([0.5, 0.5]))
    table.end_player_pass()
    np.testing.assert_allclose(table.regrets[key], [2.0, -2.0])
    # Iteration 2 (t = 1): positive * 1^1.5/(1^1.5+1) = 1/2, negative * 1^0/(1^0+1) = 1/2.
    table.begin_iteration()
    table.add(key, np.array([1.0, 1.0]), own_reach=1.0, sigma=np.array([1.0, 0.0]))
    table.end_player_pass()
    np.testing.assert_allclose(table.regrets[key], [2.0 * 0.5 + 1.0, -2.0 * 0.5 + 1.0])
    # Average weights: 1^2 on iteration 1, 2^2 on iteration 2.
    np.testing.assert_allclose(table.weighted_sum[key], [1 * 0.5 + 4 * 1.0, 1 * 0.5 + 4 * 0.0])


# ---------------------------------------------------------------- against OpenSpiel
@pytest.mark.parametrize("game_name,make_game,iterations", [
    ("kuhn_poker", kuhn_os, 200),
    ("leduc_poker", leduc_os, 15),
])
def test_dcfr_matches_openspiel(game_name, make_game, iterations):
    tree = build_tree(make_game())
    ours = DCFRTable()
    game = pyspiel.load_game(game_name)
    theirs = discounted_cfr.DCFRSolver(game)
    for _ in range(iterations):
        alternating_iteration(tree, ours)
        theirs.evaluate_and_update_policy()
    states = openspiel_states(game)
    assert max_policy_difference(ours.policy("average"), theirs.average_policy(), states) < 1e-9
    assert max_policy_difference(ours.policy("current"), theirs.current_policy(), states) < 1e-9


@pytest.mark.parametrize("gamma_start", [30.0, None])
def test_hs_dcfr_matches_openspiel_with_schedule(gamma_start):
    """Drive OpenSpiel's DCFR with the HS formulas and compare."""
    n = 200
    tree = build_tree(kuhn_os())
    ours = HSDCFRTable(n=n, gamma_start=gamma_start)
    game = pyspiel.load_game("kuhn_poker")
    theirs = discounted_cfr.DCFRSolver(game)
    for t in range(1, n + 1):
        alternating_iteration(tree, ours)
        theirs.alpha = 1 + 3 * t / n
        theirs.beta = -1 - 2 * t / n
        theirs.gamma = 2.0 if gamma_start is None else gamma_start - 5 * t / n
        theirs.evaluate_and_update_policy()
    states = openspiel_states(game)
    assert max_policy_difference(ours.policy("average"), theirs.average_policy(), states) < 1e-9


def test_hs_schedule_values_and_cap():
    table = HSDCFRTable(n=100)
    table.iteration = 51  # t = 50 finished iterations
    assert table.regret_exponents("any") == pytest.approx((2.5, -2.0))
    assert table.average_gamma() == pytest.approx(30 - 5 * 51 / 100)
    table.iteration = 500  # past n: keep the final values
    assert table.regret_exponents("any") == pytest.approx((4.0, -3.0))
    assert table.average_gamma() == pytest.approx(25.0)


# ---------------------------------------------------------------- LAD-CFR
def test_lad_progress_update_by_hand():
    table = LADCFRTable(lam=0.05, tau=0.05)
    key = "I"
    # Nothing seen yet: ewma 0.5, p = exp(-10), so alpha is about 1.
    assert table.progress(key) == pytest.approx(math.exp(-10))

    # Iteration 1: strategy goes from [0.5, 0.5] to [1, 0], change = 0.5.
    table.begin_iteration()
    table.strategy(key, 2)
    table.add(key, np.array([1.0, -1.0]), 1.0, np.array([0.5, 0.5]))
    table.end_player_pass()
    assert table.change_ewma[key] == pytest.approx(0.95 * 0.5 + 0.05 * 0.5)

    # Iteration 2: strategy stays [1, 0], change = 0.
    table.begin_iteration()
    table.add(key, np.array([1.0, -1.0]), 1.0, np.array([1.0, 0.0]))
    table.end_player_pass()
    assert table.change_ewma[key] == pytest.approx(0.95 * 0.5)

    # Iteration 3 uses p = exp(-0.475 / 0.05) in the HS formulas.
    p = math.exp(-0.475 / 0.05)
    assert table.regret_exponents(key) == pytest.approx((1 + 3 * p, -1 - 2 * p))
    assert table.average_gamma() == 2.0


def test_lad_progress_is_local():
    """Two infosets that change differently get different discounts."""
    table = LADCFRTable()
    table.change_ewma = {"calm": 0.0, "busy": 0.5}
    table.regrets = {"calm": np.zeros(2), "busy": np.zeros(2)}
    assert table.regret_exponents("calm") == pytest.approx((4.0, -3.0))
    assert table.regret_exponents("busy")[0] == pytest.approx(1.0, abs=1e-3)


def test_lad_with_every_infoset_settled_is_dcfr_4_minus3():
    """If p_I = 1 everywhere, LAD-CFR must be exactly DCFR(4, -3, 2)."""
    tree = build_tree(Kuhn())
    lad = LADCFRTable(tau=1e300)  # exp(-x / huge) = 1
    dcfr = DCFRTable(alpha=4.0, beta=-3.0, gamma=2.0)
    for _ in range(300):
        alternating_iteration(tree, lad)
        alternating_iteration(tree, dcfr)
    for key, probs in dcfr.policy("average").items():
        np.testing.assert_allclose(lad.policy("average")[key], probs, atol=1e-12)


def test_gad_gives_every_infoset_the_same_discount():
    tree = build_tree(Kuhn())
    table = GADCFRTable()
    for _ in range(50):
        alternating_iteration(tree, table)
    values = {table.regret_exponents(key) for key in table.regrets}
    assert len(values) == 1
    expected = float(np.mean(list(table.all_progress().values())))
    # shared_progress was fixed at the start of the last iteration, so it lags by one update.
    assert 0.0 < table.shared_progress <= 1.0
    assert abs(table.shared_progress - expected) < 0.2


# ---------------------------------------------------------------- PCFR+
def test_pcfr_plus_uses_last_regret_as_prediction():
    table = PCFRPlusTable()
    key = "I"
    table.begin_iteration()
    table.strategy(key, 2)
    table.add(key, np.array([1.0, -3.0]), 1.0, np.array([0.5, 0.5]))
    table.end_player_pass()
    # R = max(0, [1, -3]) = [1, 0]; prediction m = [1, -3]; R + m = [2, -3] -> [1, 0].
    np.testing.assert_allclose(table.regrets[key], [1.0, 0.0])
    np.testing.assert_allclose(table.strategy(key, 2), [1.0, 0.0])

    table.begin_iteration()
    table.add(key, np.array([-0.5, 2.0]), 1.0, np.array([1.0, 0.0]))
    table.end_player_pass()
    # R = [0.5, 2.0]; R + m = [0.0, 4.0] -> [0, 1].
    np.testing.assert_allclose(table.regrets[key], [0.5, 2.0])
    np.testing.assert_allclose(table.strategy(key, 2), [0.0, 1.0])


# ---------------------------------------------------------------- all solvers
@pytest.mark.parametrize("name", list(LABELS))
def test_every_solver_converges_on_kuhn(name):
    tree = build_tree(Kuhn())
    table, step = make_solver(name, n_iterations=2000)
    for _ in range(2000):
        step(tree, table)
    policy = table.policy(own_average_kind(name))
    limit = 2e-2 if name == "cfr" else 1e-3
    assert exploitability(tree, policy) < limit
    # Kuhn's game value for player 0 is -1/18.
    assert expected_value(tree, policy, 0) == pytest.approx(-1 / 18, abs=5e-3)


def test_every_solver_visits_the_same_nodes_per_iteration():
    """So comparing at equal iterations is a matched compute budget."""
    tree = build_tree(Kuhn())
    counts = set()
    for name in LABELS:
        table, step = make_solver(name, n_iterations=10)
        counts.add(step(tree, table)["nodes_visited"])
    assert len(counts) == 1
