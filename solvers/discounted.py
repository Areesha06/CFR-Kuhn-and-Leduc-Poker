"""The discounted CFR family: DCFR, HS-DCFR, and our LAD-CFR (+ its global ablation).

All of these use the SAME update rule (Brown & Sandholm 2019, Eq. 2 and 3 of the
HS paper). On iteration t+1, for every action a at an information set I:

    R(I,a) = R(I,a) * t^alpha / (t^alpha + 1) + r(I,a)     if R(I,a) > 0
    R(I,a) = R(I,a) * t^beta  / (t^beta  + 1) + r(I,a)     otherwise
    C(I,a) = C(I,a) + (t+1)^gamma * reach_i(I) * sigma(I,a)

Note on C: the DCFR paper writes it as C * (t/(t+1))^gamma + reach * sigma.
For a FIXED gamma both forms give exactly the same average strategy (we test
this against OpenSpiel's DCFRSolver). We use the (t+1)^gamma form because it
is what OpenSpiel does, and only with it does our HS-DCFR reproduce the HS
paper's own finding that gamma_start = 30 is best on Kuhn (see the README).

The algorithms only differ in WHERE alpha, beta and gamma come from:

    DCFR      fixed (1.5, 0, 2)
    HS-DCFR   alpha = 1 + 3 t/n, beta = -1 - 2 t/n, gamma = 30 - 5 t/n
              (n = total iterations, must be known before the run starts)
    LAD-CFR   alpha_I = 1 + 3 p_I, beta_I = -1 - 2 p_I, gamma = 2
              (p_I = how settled THIS infoset's strategy is, no n needed)
    GAD-CFR   same as LAD but one shared p for the whole game (ablation)

Here t is the number of iterations already finished (t = 0 on the first one),
exactly as in the equations above. Updates alternate between the players, as
in CFR+, DCFR and the HS paper.
"""

import math

import numpy as np

from solvers.cfr import cfr_traverse
from solvers.regret_table import RegretTable, regret_matching


def discount_factor(t, exponent):
    """t^e / (t^e + 1), the DCFR weight on the old regret."""
    # On the very first iteration there is no old regret, so the weight does not matter.
    if t < 1:
        return 0.0
    power = t ** exponent
    return power / (power + 1.0)


class DiscountedRegretTable(RegretTable):
    """Base class. Subclasses only choose alpha, beta (per infoset) and gamma."""

    def __init__(self):
        super().__init__()
        # The solver's own average strategy (weighted with gamma).
        self.weighted_sum = {}

    # ----- the three hyperparameters (subclasses override these) -----
    def regret_exponents(self, key):
        """Return (alpha, beta) used for this infoset on this iteration."""
        raise NotImplementedError

    def average_gamma(self):
        """Return gamma used for the average strategy on this iteration."""
        raise NotImplementedError

    # ----- iteration bookkeeping -----
    def finished_iterations(self):
        # self.iteration is 1 on the first iteration, so t = iteration - 1.
        return self.iteration - 1

    def begin_iteration(self):
        """Called once at the start of every iteration, before any tree walk."""
        self.iteration += 1

    def end_player_pass(self):
        """Apply one player's regrets right away (alternating updates)."""
        self._apply_pending()

    # ----- the actual DCFR update -----
    def _update_regrets(self, key, regret_delta):
        regrets = self.regrets[key]
        t = self.finished_iterations()
        alpha, beta = self.regret_exponents(key)

        # Positive and negative regrets are forgotten at different speeds.
        positive_weight = discount_factor(t, alpha)
        negative_weight = discount_factor(t, beta)
        regrets *= np.where(regrets > 0, positive_weight, negative_weight)

        # Then add this iteration's regret.
        regrets += regret_delta

    def _apply_pending(self):
        # Iteration number t+1 (1 on the first iteration) raised to gamma.
        weight = float(self.iteration) ** self.average_gamma()

        for key, played_strategy in self.pending_strategy.items():
            if key not in self.weighted_sum:
                self.weighted_sum[key] = np.zeros(len(played_strategy))
            self.weighted_sum[key] += weight * played_strategy

        # The parent updates regrets (through _update_regrets) and the
        # uniform / linear averages we keep for the averaging ablation.
        super()._apply_pending()

    def policy(self, kind):
        """Adds kind='average': the solver's own gamma-weighted average."""
        if kind != "average":
            return super().policy(kind)
        return {key: regret_matching(scores) for key, scores in self.weighted_sum.items()}


class DCFRTable(DiscountedRegretTable):
    """Discounted CFR with fixed hyperparameters (default 1.5, 0, 2)."""

    def __init__(self, alpha=1.5, beta=0.0, gamma=2.0):
        super().__init__()
        self.alpha, self.beta, self.gamma = alpha, beta, gamma

    def regret_exponents(self, key):
        return self.alpha, self.beta

    def average_gamma(self):
        return self.gamma


class HSDCFRTable(DiscountedRegretTable):
    """HS-DCFR(30) from Zhang, McAleer & Sandholm (AAAI 2026), Eq. 4.

    n is the planned number of iterations. If the run goes past n we keep the
    final values (t/n is capped at 1), so the schedule stays inside the range
    where the HS convergence proof holds.
    gamma_start=30 gives HS-DCFR(30); gamma_start=15 gives HS-DCFR(15);
    gamma_start=None keeps gamma fixed at 2 (only alpha and beta are scheduled).
    """

    def __init__(self, n, gamma_start=30.0):
        super().__init__()
        if n < 1:
            raise ValueError("HS-DCFR needs the total number of iterations n >= 1")
        self.n = n
        self.gamma_start = gamma_start

    def schedule_progress(self, t):
        return min(t / self.n, 1.0)

    def regret_exponents(self, key):
        # Used to discount the regret built up to iteration t.
        s = self.schedule_progress(self.finished_iterations())
        return 1.0 + 3.0 * s, -1.0 - 2.0 * s

    def average_gamma(self):
        # Used to weight the strategy played on iteration t+1.
        if self.gamma_start is None:
            return 2.0
        return self.gamma_start - 5.0 * self.schedule_progress(self.iteration)


class LADCFRTable(DiscountedRegretTable):
    """LAD-CFR: Local Adaptive Discounting (our method).

    Every infoset I keeps a moving average of how much its strategy changes:

        change_I = 0.5 * || sigma_new(I) - sigma_old(I) ||_1        (in [0, 1])
        ewma_I   = (1 - lam) * ewma_I + lam * change_I
        p_I      = exp(-ewma_I / tau)                                 (in (0, 1])

    p_I near 0 means "still moving", p_I near 1 means "settled". It replaces
    HS's t/n inside the HS formulas, separately for every infoset:

        alpha_I = 1 + 3 p_I,   beta_I = -1 - 2 p_I,   gamma = 2 (global)

    A moving infoset forgets old regret quickly (alpha near 1), a settled one
    keeps it (alpha near 4). No total iteration count is needed.
    ewma starts at 0.5, so every infoset starts as "moving" (p is about 0).
    """

    def __init__(self, lam=0.05, tau=0.05, gamma=2.0, initial_change=0.5):
        super().__init__()
        self.lam, self.tau, self.gamma = lam, tau, gamma
        self.initial_change = initial_change
        self.change_ewma = {}

    def progress(self, key):
        """p_I, using the strategy changes up to the previous iteration."""
        ewma = self.change_ewma.get(key, self.initial_change)
        return math.exp(-ewma / self.tau)

    def regret_exponents(self, key):
        p = self.progress(key)
        return 1.0 + 3.0 * p, -1.0 - 2.0 * p

    def average_gamma(self):
        return self.gamma

    def _update_regrets(self, key, regret_delta):
        # The strategy this infoset played on this iteration.
        old_strategy = regret_matching(self.regrets[key])
        # Normal DCFR update, with this infoset's own alpha and beta.
        super()._update_regrets(key, regret_delta)
        # The strategy it will play on the next iteration.
        new_strategy = regret_matching(self.regrets[key])

        # Measure the change only AFTER using p_I, so p_I never sees the future.
        change = 0.5 * np.abs(new_strategy - old_strategy).sum()
        ewma = self.change_ewma.get(key, self.initial_change)
        self.change_ewma[key] = (1.0 - self.lam) * ewma + self.lam * change

    def all_progress(self):
        """p_I for every infoset seen so far (used for logging and GAD)."""
        return {key: self.progress(key) for key in self.regrets}


class GADCFRTable(LADCFRTable):
    """Ablation: Global Adaptive Discounting.

    Same stability signal as LAD-CFR, but averaged over all infosets into ONE
    p that every infoset uses. If LAD beats GAD, the gain comes from making the
    discount local, not just from making it adaptive.
    The shared p is fixed at the start of each iteration so both players use
    the same value.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.shared_progress = 0.0

    def begin_iteration(self):
        super().begin_iteration()
        values = list(self.all_progress().values())
        self.shared_progress = float(np.mean(values)) if values else 0.0

    def regret_exponents(self, key):
        p = self.shared_progress
        return 1.0 + 3.0 * p, -1.0 - 2.0 * p


def alternating_iteration(tree, table):
    """One iteration with alternating updates (player 0, then player 1)."""
    table.begin_iteration()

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
