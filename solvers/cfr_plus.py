"""Train CFR+ using the existing CFR tree walk."""

import numpy as np

from solvers.cfr import cfr_traverse
from solvers.regret_table import RegretTable


class CFRPlusRegretTable(RegretTable):
    def _update_regrets(self, key, regret_delta):
        # First add up the changes from all visits to this decision.
        totals = self.regrets[key]
        totals += regret_delta

        # CFR+ turns any negative total into zero.
        np.maximum(totals, 0.0, out=totals)

    def end_player_pass(self):
        """Save one player's regret changes and the strategy they used."""
        self._apply_pending()


def cfr_plus_iteration(tree, table):
    """Give both players one turn to update their strategy."""
    # Both players are in the same iteration for the linear average.
    table.iteration += 1

    # Walk the tree for player 0 and apply their changes right away.
    value0, nodes0 = cfr_traverse(tree, table, traverser=0)
    table.end_player_pass()

    # Player 1 now learns against player 0's updated strategy.
    value1, nodes1 = cfr_traverse(tree, table, traverser=1)
    table.end_player_pass()

    return {
        "value0": value0,
        "value1": value1,
        "nodes_visited": nodes0 + nodes1,
    }