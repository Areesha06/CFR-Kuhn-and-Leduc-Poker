"""Turn the CSVs from experiments/compare.py into tables and plots.

    python -m experiments.analyze                 # everything found in results/compare
    python -m experiments.analyze --games leduc

Writes to results/analysis/:
    final_table.md / .csv          exploitability at 100 / 1000 / 10000 iterations
    iterations_to_target.csv       first iteration reaching 1e-2, 1e-3, 1e-4
    averaging_table.csv            current vs uniform vs linear vs own average
    sensitivity_<game>.csv         LAD-CFR over lam x tau (if the sweep was run)
    progress_summary_<game>.csv    how settled the infosets are over time (LAD)
    <game>_*.png                   plots (see PLOTS in the README)
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# One fixed colour per solver (the same in every plot). Line style and marker
# also differ, so the plots still work in black and white or for colour blindness.
STYLE = {
    "cfr":        dict(color="#257de0", ls=":",  marker="o"),
    "cfr-plus":   dict(color="#f47230", ls="--", marker="s"),
    "dcfr":       dict(color="#00b894", ls="-.", marker="^"),
    "pcfr-plus":  dict(color="#f2a600", ls=":",  marker="v"),
    "hs-dcfr":    dict(color="#ee7fac", ls="--", marker="D"),
    "hs-dcfr-g2": dict(color="#008a17", ls="-.", marker="P"),
    "gad-cfr":    dict(color="#6a4ce2", ls="--", marker="X"),
    "lad-cfr":    dict(color="#ec4647", ls="-",  marker="*"),
}
HS_N_STYLE = {100: ":", 1000: "-.", 10000: "--"}
TARGETS = (1e-2, 1e-3, 1e-4)
BUDGETS = (100, 1000, 10000)
KIND_LABELS = {"current": "Current", "avg_uniform": "Uniform avg",
               "avg_linear": "Linear avg", "own": "Solver's own avg"}


def load(compare_dir, game):
    frames = [pd.read_csv(p) for p in sorted(compare_dir.glob(f"{game}_*.csv"))
              if not p.name.endswith("_progress.csv")]
    if not frames:
        return None
    data = pd.concat(frames, ignore_index=True)
    data["T"] = data.groupby("spec")["iteration"].transform("max")
    data["hs_n"] = data["spec"].str.extract(r"n=(\d+)")[0].astype(float)
    return data


def main_runs(data):
    """The default-setting runs (no lam/tau overrides), one per spec, longest T."""
    runs = data[~data["spec"].str.contains("lam=|tau=")]
    longest = runs.groupby("spec")["T"].transform("max")
    return runs[runs["T"] == longest]


def value_at(run, iteration, column="exploitability_own"):
    row = run[run["iteration"] == iteration]
    return float(row[column].iloc[0]) if len(row) else np.nan


# ---------------------------------------------------------------- tables
def final_table(data, game):
    runs = main_runs(data)
    rows = []
    for spec, run in runs.groupby("spec"):
        name = run["solver"].iloc[0]
        # HS-DCFR only counts at the budget it was planned for (n = budget).
        if name.startswith("hs-dcfr"):
            n = int(run["hs_n"].iloc[0])
            if n not in BUDGETS:
                continue
            label = "HS-DCFR(30)" if name == "hs-dcfr" else "HS-DCFR (γ=2)"
            for budget in BUDGETS:
                if budget == n:
                    rows.append(dict(game=game, solver=name, label=label + " [n = budget]",
                                     budget=budget,
                                     avg=value_at(run, budget),
                                     current=value_at(run, budget, "exploitability_current")))
            continue
        for budget in BUDGETS:
            rows.append(dict(game=game, solver=name, label=run["label"].iloc[0], budget=budget,
                             avg=value_at(run, budget),
                             current=value_at(run, budget, "exploitability_current")))
    table = pd.DataFrame(rows).dropna(subset=["avg"])
    wide = table.pivot_table(index=["solver", "label"], columns="budget", values="avg")
    order = [s for s in STYLE if s in wide.index.get_level_values(0)]
    wide = wide.reindex(order, level=0)
    return table, wide


def iterations_to_target(data, game):
    rows = []
    for spec, run in main_runs(data).groupby("spec"):
        run = run.sort_values("iteration")
        row = dict(game=game, spec=spec, label=run["label"].iloc[0])
        for target in TARGETS:
            hit = run[run["exploitability_own"] <= target]
            row[f"iters_to_{target:g}"] = int(hit["iteration"].iloc[0]) if len(hit) else None
        rows.append(row)
    return pd.DataFrame(rows)


def averaging_table(data, game):
    rows = []
    for spec, run in main_runs(data).groupby("spec"):
        last = run[run["iteration"] == run["T"]].iloc[0]
        row = dict(game=game, spec=spec, label=last["label"], iteration=int(last["iteration"]))
        for kind in KIND_LABELS:
            row[kind] = last[f"exploitability_{kind}"]
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- plots
def plot_lines(ax, runs, x="iteration"):
    for spec, run in runs.groupby("spec"):
        run = run.sort_values("iteration")
        name = run["solver"].iloc[0]
        style = dict(STYLE[name])
        if name == "hs-dcfr" and not np.isnan(run["hs_n"].iloc[0]):
            style["ls"] = HS_N_STYLE.get(int(run["hs_n"].iloc[0]), "--")
        width = 2.6 if name == "lad-cfr" else 1.6
        y = run["exploitability_own"].clip(lower=1e-15)
        ax.plot(run[x], y, color=style["color"], ls=style["ls"], lw=width,
                marker=style["marker"], markevery=max(1, len(run) // 8), ms=6,
                label=run["label"].iloc[0])


def finish(ax, title, xlabel="Iterations (each = one full tree walk per player)"):
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Exploitability of the average strategy")
    ax.set_title(title)
    ax.grid(True, which="major", color="#dddddd", lw=0.6)
    ax.legend(fontsize=8, frameon=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def select(runs, specs):
    return runs[runs["spec"].isin(specs)]


def save(fig, path):
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("saved", path)


def make_plots(data, game, out):
    runs = main_runs(data)
    T = int(runs["T"].max())
    hs_full = f"hs-dcfr:n={T}"
    title = game.capitalize() + " poker"

    groups = {
        "main": (["cfr", "cfr-plus", "dcfr", "pcfr-plus", hs_full, "lad-cfr"],
                 f"{title}: LAD-CFR vs baselines (HS-DCFR told n={T})"),
        "ablation": (["dcfr", f"hs-dcfr-g2:n={T}", "gad-cfr", "lad-cfr"],
                     f"{title}: what makes the discount work (all γ = 2)"),
        "anytime": (["dcfr", "hs-dcfr:n=100", "hs-dcfr:n=1000", f"hs-dcfr:n={T}", "lad-cfr"],
                    f"{title}: HS-DCFR needs n, LAD-CFR does not"),
    }
    for name, (specs, plot_title) in groups.items():
        chosen = select(runs, specs)
        if chosen.empty:
            continue
        fig, ax = plt.subplots(figsize=(7.5, 4.8))
        plot_lines(ax, chosen)
        finish(ax, plot_title)
        if name == "anytime":
            for n, ls in HS_N_STYLE.items():
                if n < T:
                    ax.axvline(n, color="#999999", lw=0.8, ls=ls)
        save(fig, out / f"{game}_{name}.png")

    # Same main comparison against wall-clock time.
    chosen = select(runs, groups["main"][0])
    if not chosen.empty:
        fig, ax = plt.subplots(figsize=(7.5, 4.8))
        plot_lines(ax, chosen, x="training_seconds")
        finish(ax, f"{title}: exploitability vs training time",
               xlabel="Training time in seconds (evaluation excluded)")
        save(fig, out / f"{game}_vs_time.png")

    # Averaging ablation: grouped bars at the final iteration.
    table = averaging_table(data, game)
    table = table[~table["spec"].str.startswith("hs-dcfr:n=") | (table["spec"] == hs_full)]
    if not table.empty:
        order = {s: i for i, s in enumerate(STYLE)}
        table = table.assign(o=table["spec"].str.split(":").str[0].map(order)).sort_values("o")
        fig, ax = plt.subplots(figsize=(9, 4.5))
        x = np.arange(len(table))
        width = 0.2
        shades = ["#9c9c9c", "#84b9f3", "#338ced", "#0f4a96"]
        for i, kind in enumerate(KIND_LABELS):
            ax.bar(x + (i - 1.5) * width, table[kind].clip(lower=1e-15), width * 0.9,
                   color=shades[i], label=KIND_LABELS[kind])
        ax.set_xticks(x, table["label"], rotation=25, ha="right", fontsize=8)
        ax.set_yscale("log")
        ax.set_ylabel(f"Exploitability at iteration {T}")
        ax.set_title(f"{title}: which strategy do we output?")
        ax.legend(fontsize=8, frameon=False)
        ax.grid(True, axis="y", color="#dddddd", lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        save(fig, out / f"{game}_averaging.png")


def progress_plots(compare_dir, game, out):
    files = [p for p in compare_dir.glob(f"{game}_lad-cfr_T*_progress.csv")]
    if not files:
        return
    progress = pd.read_csv(max(files, key=lambda p: int(p.stem.split("_T")[1].split("_")[0])))
    progress["round"] = progress["infoset"].map(infoset_round)
    summary = progress.groupby("iteration")["progress"].describe(percentiles=[0.1, 0.5, 0.9])
    by_round = progress.groupby(["iteration", "round"])["progress"].mean().unstack()
    by_round.columns = [f"mean_p_round{c}" for c in by_round.columns]
    # Spread of "settledness": how many times bigger is the most-moving infoset's
    # change than the calmest one's.
    spread = progress.groupby("iteration")["change_ewma"].agg(
        lambda s: s.max() / max(s.min(), 1e-300))
    table = summary.join(by_round).assign(change_spread_max_over_min=spread)
    table.to_csv(out / f"progress_summary_{game}.csv")
    print("saved", out / f"progress_summary_{game}.csv")

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    it = summary.index
    ax.fill_between(it, summary["10%"], summary["90%"], color="#ec4647", alpha=0.15,
                    label="10th–90th percentile of infosets")
    ax.plot(it, summary["50%"], color="#ec4647", lw=2, label="Median infoset")
    if by_round.shape[1] > 1:
        ax.plot(it, by_round.iloc[:, 0], color="#257de0", ls="--", lw=1.4,
                label="Mean, round-1 infosets")
        ax.plot(it, by_round.iloc[:, 1], color="#6a4ce2", ls=":", lw=1.6,
                label="Mean, round-2 infosets")
    ax.set_xscale("log")
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("Iterations")
    ax.set_ylabel("Progress p_I  (0 = still moving, 1 = settled)")
    ax.set_title(f"{game.capitalize()} poker: infosets settle at very different speeds (LAD-CFR)")
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax.grid(True, color="#dddddd", lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    save(fig, out / f"{game}_progress.png")


def infoset_round(key):
    # Leduc keys are "card|board|round1|round2"; board "-" means round 1.
    parts = str(key).split("|")
    if len(parts) == 4:
        return 1 if parts[1] == "-" else 2
    return 1  # Kuhn has one round


def sensitivity(data, game, out):
    sweep = data[data["spec"].str.startswith("lad-cfr:")]
    if sweep.empty:
        return
    sweep = sweep[sweep["iteration"] == sweep["T"]].copy()
    settings = sweep["spec"].str.extract(r"lam=([\d.e-]+),tau=([\d.e-]+)").astype(float)
    sweep["lam"], sweep["tau"] = settings[0], settings[1]
    grid = sweep.pivot_table(index="lam", columns="tau", values="exploitability_own")
    grid.to_csv(out / f"sensitivity_{game}.csv")
    print("saved", out / f"sensitivity_{game}.csv")

    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    image = ax.imshow(np.log10(grid.values), cmap="Blues_r", aspect="auto")
    ax.set_xticks(range(grid.shape[1]), [f"{v:g}" for v in grid.columns])
    ax.set_yticks(range(grid.shape[0]), [f"{v:g}" for v in grid.index])
    ax.set_xlabel("τ (how small a change counts as settled)")
    ax.set_ylabel("λ (memory of the moving average)")
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            ax.text(j, i, f"{grid.values[i, j]:.2e}", ha="center", va="center", fontsize=8,
                    color="white" if np.log10(grid.values[i, j]) < np.log10(grid.values).mean()
                    else "black")
    ax.set_title(f"{game.capitalize()}: LAD-CFR exploitability at T={int(sweep['T'].iloc[0])}")
    fig.colorbar(image, ax=ax, label="log10 exploitability")
    save(fig, out / f"{game}_sensitivity.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--compare-dir", type=Path, default=Path("results") / "compare")
    parser.add_argument("--sweep-dir", type=Path, default=Path("results") / "sweep")
    parser.add_argument("--out-dir", type=Path, default=Path("results") / "analysis")
    parser.add_argument("--games", nargs="+", default=["kuhn", "leduc"])
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    finals, targets, averaging, markdown = [], [], [], []
    for game in args.games:
        data = load(args.compare_dir, game)
        if data is None:
            print(f"no results for {game}, skipping")
            continue
        long_table, wide = final_table(data, game)
        finals.append(long_table)
        targets.append(iterations_to_target(data, game))
        averaging.append(averaging_table(data, game))
        markdown.append(f"## {game.capitalize()} poker: exploitability of the output strategy\n")
        markdown.append(wide.map(lambda v: f"{v:.2e}" if pd.notna(v) else "")
                        .reset_index().drop(columns="solver").to_markdown(index=False, disable_numparse=True))
        markdown.append("")
        make_plots(data, game, args.out_dir)
        progress_plots(args.compare_dir, game, args.out_dir)
        sweep = load(args.sweep_dir, game)
        if sweep is not None:
            sensitivity(sweep, game, args.out_dir)

    if finals:
        pd.concat(finals).to_csv(args.out_dir / "final_table.csv", index=False)
        pd.concat(targets).to_csv(args.out_dir / "iterations_to_target.csv", index=False)
        pd.concat(averaging).to_csv(args.out_dir / "averaging_table.csv", index=False)
        (args.out_dir / "final_table.md").write_text("\n".join(markdown), encoding="utf-8")
        print("saved tables to", args.out_dir)


if __name__ == "__main__":
    main()
