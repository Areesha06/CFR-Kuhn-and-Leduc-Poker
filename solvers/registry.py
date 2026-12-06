"""One place that knows every solver, so experiments can pick them by name."""

from solvers.cfr import cfr_iteration
from solvers.cfr_plus import CFRPlusRegretTable, cfr_plus_iteration
from solvers.discounted import (
    DCFRTable,
    GADCFRTable,
    HSDCFRTable,
    LADCFRTable,
    alternating_iteration,
)
from solvers.pcfr_plus import PCFRPlusTable
from solvers.regret_table import RegretTable

# Pretty names for tables and plots.
LABELS = {
    "cfr": "CFR",
    "cfr-plus": "CFR+",
    "dcfr": "DCFR",
    "pcfr-plus": "PCFR+",
    "hs-dcfr": "HS-DCFR(30)",
    "hs-dcfr-g2": "HS-DCFR (γ=2)",
    "gad-cfr": "GAD-CFR (global)",
    "lad-cfr": "LAD-CFR (ours)",
}

# Which average each solver reports as its answer.
# CFR uses the plain average, CFR+ the linear one, the rest their own gamma average.
OWN_AVERAGE = {
    "cfr": "avg_uniform",
    "cfr-plus": "avg_linear",
}


def make_solver(name, n_iterations=None, lam=0.05, tau=0.05):
    """Return (table, iteration_function) for a solver name.

    n_iterations is only used by HS-DCFR (it needs to know the run length).
    lam and tau are only used by LAD-CFR and GAD-CFR.
    """
    if name == "cfr":
        return RegretTable(), cfr_iteration
    if name == "cfr-plus":
        return CFRPlusRegretTable(), cfr_plus_iteration
    if name == "dcfr":
        return DCFRTable(), alternating_iteration
    if name == "pcfr-plus":
        return PCFRPlusTable(), alternating_iteration
    if name == "hs-dcfr":
        return HSDCFRTable(n=_need_n(n_iterations), gamma_start=30.0), alternating_iteration
    if name == "hs-dcfr-g2":
        return HSDCFRTable(n=_need_n(n_iterations), gamma_start=None), alternating_iteration
    if name == "gad-cfr":
        return GADCFRTable(lam=lam, tau=tau), alternating_iteration
    if name == "lad-cfr":
        return LADCFRTable(lam=lam, tau=tau), alternating_iteration
    raise ValueError(f"unknown solver {name!r}; choose from {list(LABELS)}")


def own_average_kind(name):
    return OWN_AVERAGE.get(name, "average")


def _need_n(n_iterations):
    if not n_iterations:
        raise ValueError("HS-DCFR needs n_iterations (the planned run length)")
    return n_iterations
