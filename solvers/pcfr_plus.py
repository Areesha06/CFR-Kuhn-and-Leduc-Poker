"""Predictive CFR+ (Farina, Kroer & Sandholm, AAAI 2021). A baseline.

PCFR+ keeps RM+ regrets (never negative) and also remembers the last
instantaneous regret m. It plays as if the next regret will equal the last one:

    R(I)      = max(0, R(I) + r(I))                 (same as CFR+)
    m(I)      = r(I)
    sigma(I)  is proportional to max(0, R(I) + m(I))

The average strategy uses quadratic weights (gamma = 2), as in the paper.
Updates alternate between players.
"""

import numpy as np

from solvers.discounted import DiscountedRegretTable
from solvers.regret_table import regret_matching


class PCFRPlusTable(DiscountedRegretTable):
    def __init__(self, gamma=2.0):
        super().__init__()
        self.gamma = gamma
        self.last_regret = {}

    def regret_exponents(self, key):
        # Not used: PCFR+ replaces the regret update below.
        return 0.0, 0.0

    def average_gamma(self):
        return self.gamma

    def strategy(self, key, n):
        super().strategy(key, n)  # creates the tables on the first visit
        if key not in self.last_regret:
            self.last_regret[key] = np.zeros(n)
        # The prediction: add the last regret before regret matching.
        return regret_matching(self.regrets[key] + self.last_regret[key])

    def _update_regrets(self, key, regret_delta):
        regrets = self.regrets[key]
        regrets += regret_delta
        np.maximum(regrets, 0.0, out=regrets)
        self.last_regret[key] = np.array(regret_delta, dtype=float)

    def policy(self, kind):
        if kind == "current":
            return {
                key: regret_matching(regrets + self.last_regret[key])
                for key, regrets in self.regrets.items()
            }
        return super().policy(kind)
