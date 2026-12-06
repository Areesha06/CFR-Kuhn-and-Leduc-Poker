# CFR, CFR+ and LAD-CFR on Kuhn and Leduc Poker

AI course project (CS/CE 351/363, Habib University). We solve Kuhn and Leduc
poker with counterfactual regret minimization, check every result against
OpenSpiel, and propose **LAD-CFR (Local Adaptive Discounting)**: a CFR variant
in which every information set chooses its own discount based on how settled
its strategy is.

## Setup

```bash
pip install -r requirements.txt     # open_spiel, numpy, matplotlib, pandas, tabulate, pytest
python -m pytest -q                 # 46 tests, about 15 seconds
```

## Repository map

| Path | What it is |
|---|---|
| `games/kuhn.py`, `games/leduc.py` | Our game implementations (infoset keys never contain the opponent's card) |
| `games/openspiel_wrapper.py`, `games/os_bridge.py` | OpenSpiel versions of the games, used to validate ours |
| `solvers/tree.py` | Builds the full game tree once |
| `solvers/cfr.py`, `solvers/regret_table.py` | Vanilla CFR: tree walk + regret table |
| `solvers/cfr_plus.py` | CFR+ (RM+, alternating updates, linear average) |
| `solvers/discounted.py` | **DCFR, HS-DCFR, LAD-CFR (ours), GAD-CFR (ablation)** |
| `solvers/pcfr_plus.py` | Predictive CFR+ baseline |
| `solvers/registry.py` | Picks a solver by name (`make_solver("lad-cfr")`) |
| `eval/best_response.py`, `eval/exploitability.py` | Best response per infoset and exploitability |
| `experiments/compare.py` | Runs solvers, saves exploitability at checkpoints |
| `experiments/analyze.py` | Makes every table and plot for the report |
| `experiments/run_all.sh` | Reproduces all experiments |
| `experiments/run.py`, `plot.py`, `head_to_head.py`, `cli_demo.py` | Interim CFR / CFR+ runner, plots, matchups and the playable demo |

## The algorithms

All discounted solvers share one update (Brown & Sandholm 2019). With t = the
number of finished iterations, on iteration t+1 and for every action a at infoset I:

```
R(I,a) <- R(I,a) * t^alpha / (t^alpha + 1) + r(I,a)     if R(I,a) > 0
R(I,a) <- R(I,a) * t^beta  / (t^beta  + 1) + r(I,a)     otherwise
C(I,a) <- C(I,a) + (t+1)^gamma * reach_i(I) * sigma(I,a)          (average strategy)
```

They differ only in where alpha, beta and gamma come from:

| Solver | alpha | beta | gamma | Needs total iterations n? |
|---|---|---|---|---|
| DCFR | 1.5 | 0 | 2 | no |
| HS-DCFR(30) | 1 + 3t/n | -1 - 2t/n | 30 - 5t/n | **yes** |
| HS-DCFR (γ=2) | 1 + 3t/n | -1 - 2t/n | 2 | **yes** |
| GAD-CFR (ablation) | 1 + 3p | -1 - 2p | 2 | no (p = mean of all p_I) |
| **LAD-CFR (ours)** | 1 + 3p_I | -1 - 2p_I | 2 | **no** |

LAD-CFR measures how much each infoset's strategy moves and turns that into a
progress value p_I in (0, 1]:

```
change_I = 0.5 * || sigma_next(I) - sigma_now(I) ||_1        (0 = no change, 1 = completely different)
ewma_I   = (1 - lambda) * ewma_I + lambda * change_I          (starts at 0.5)
p_I      = exp(-ewma_I / tau)                                 (lambda = tau = 0.05)
```

p_I replaces HS's t/n. An infoset whose strategy still moves (p_I near 0)
forgets old regret quickly (alpha near 1). A settled one (p_I near 1) keeps its
regret (alpha near 4). Because p_I is measured, not scheduled, LAD-CFR never
needs to know how long it will run. p_I is always computed from changes up to
the previous iteration, so it never uses information from the future.

All discounted solvers, CFR+ and PCFR+ use alternating updates (player 0 updates, then player 1
learns against the new strategy). Vanilla CFR uses simultaneous updates, as in the interim.

## How we know the code is right

* **DCFR matches OpenSpiel's `DCFRSolver`** to 1e-9 on Kuhn and Leduc (`tests/test_discounted.py`).
* **HS-DCFR matches OpenSpiel's DCFR driven with the HS formulas** to 1e-9 on Kuhn.
* LAD-CFR with every infoset settled (p_I = 1) gives exactly DCFR(4, -3, 2).
* Hand-worked checks of one DCFR update, the LAD progress update and PCFR+'s prediction.
* All solvers reach Kuhn's game value -1/18 and every solver visits the same
  number of nodes per iteration (so equal iterations = equal compute).
* The interim tests (CFR vs OpenSpiel, Nash check, no card leakage) still pass.

Two notes for the report:

1. **The γ weighting of the average.** The DCFR/HS papers write the average as
   `C <- C * (t/(t+1))^gamma + ...`, while OpenSpiel uses `C <- C + t^gamma * ...`.
   For a fixed γ the two give exactly the same average. For HS's changing γ they
   do not: only the OpenSpiel form reproduces the HS paper's own finding that
   γ starting at 30 is best on Kuhn (we checked γ = 5, 15, 30 both ways). HS was
   implemented on OpenSpiel, so we use that form.
2. **Small differences are noise.** OpenSpiel and our code add the same numbers
   in a different order. That 1e-12 rounding difference grows over iterations
   (regret matching is sensitive to it), and on Leduc it moved one exploitability
   value by about 7%. So treat gaps of less than about 10% between two solvers as ties.

## Running the experiments

```bash
bash experiments/run_all.sh          # about 1 hour on 2 cores (JOBS=4 for 4 cores)
python -m experiments.analyze        # tables + plots into results/analysis/
```

Or run single pieces:

```bash
python -m experiments.compare --game leduc --iterations 1000 --solvers dcfr lad-cfr hs-dcfr:n=1000
python -m experiments.compare --game kuhn --iterations 1000 --out-dir results/sweep \
    --solvers lad-cfr:lam=0.2,tau=0.01
```

`compare.py` records, at about 60 log-spaced checkpoints plus 10, 30, 100, 300,
1000, 3000 and 10000: nodes visited, training seconds (evaluation excluded), and
the exploitability of four strategies — the current strategy, the uniform
average, the linear average and the solver's own average. For LAD-CFR it also
saves every infoset's p_I (`*_progress.csv`).

### Experiments and what each one shows

| Experiment | Solvers | Question | Output |
|---|---|---|---|
| Main comparison | CFR, CFR+, DCFR, PCFR+, HS-DCFR(30), LAD-CFR | Is LAD-CFR competitive at matched budgets? | `final_table.md`, `<game>_main.png`, `<game>_vs_time.png`, `iterations_to_target.csv` |
| Local vs global | DCFR, HS-DCFR (γ=2), GAD-CFR, LAD-CFR (all γ = 2) | Does making the discount *local* help, beyond making it adaptive? | `<game>_ablation.png` |
| Anytime | HS-DCFR(30) with n = 100 / 1000 / 10000, LAD-CFR | What happens when HS is given the wrong run length? | `<game>_anytime.png` |
| Averaging ablation | all | Current vs uniform vs linear vs own average | `averaging_table.csv`, `<game>_averaging.png` |
| Infoset stability | LAD-CFR | Do infosets really settle at different speeds? | `<game>_progress.png`, `progress_summary_<game>.csv` |
| Sensitivity | LAD-CFR, λ × τ ∈ {0.01, 0.05, 0.2}² | How much do LAD-CFR's two settings matter? | `<game>_sensitivity.png`, `sensitivity_<game>.csv` |

HS-DCFR only appears in `final_table.md` at the budget it was planned for
(`n = budget`), which is the fairest setting for it.

## References

* Zinkevich et al. (2007) Regret minimization in games with incomplete information. NeurIPS.
* Tammelin (2014) Solving large imperfect information games using CFR+. arXiv:1407.5042.
* Brown & Sandholm (2019) Solving imperfect-information games via discounted regret minimization. AAAI.
* Farina, Kroer & Sandholm (2021) Faster game solving via predictive Blackwell approachability. AAAI.
* Zhang, McAleer & Sandholm (2026) Faster game solving via hyperparameter schedules. AAAI.
* Meng et al. (2026) Faster game solving via asymmetry of step sizes (APCFR+). AAAI.
* Li, Schultz, Hennes & Lanctot (2026) Discovering multiagent learning algorithms with large language models. arXiv:2602.16928.
