import numpy as np

from solvers.cfr_plus import CFRPlusRegretTable


def test_clips_regrets_after_adding_both_visits():
    table = CFRPlusRegretTable()
    key = "jack_at_start"
    sigma = table.strategy(key, 2)

    # Two different deals look the same to the player.
    table.add(key, [-2.0, 2.0], own_reach=1.0, sigma=sigma)
    table.add(key, [1.0, -1.0], own_reach=1.0, sigma=sigma)
    table.end_iteration()

    np.testing.assert_allclose(table.regrets[key], [0.0, 1.0])