"""Run several solvers on one game and save exploitability at checkpoints.

Every solver walks the whole tree on every iteration, so one iteration costs
the same number of nodes for all of them. Comparing at the same iteration is
therefore a matched compute budget; we also save nodes and seconds.

A solver is given as a "spec": a name plus optional settings, e.g.

    lad-cfr                      LAD-CFR with lam=0.05, tau=0.05
    lad-cfr:lam=0.2,tau=0.01     LAD-CFR with other settings
    hs-dcfr:n=1000               HS-DCFR planned for 1000 iterations

Examples:
    python -m experiments.compare --game kuhn --iterations 1000
    python -m experiments.compare --game leduc --iterations 10000 --jobs 2 \
        --solvers cfr cfr-plus dcfr lad-cfr hs-dcfr:n=10000
"""

import argparse
import csv
from multiprocessing import Pool
from pathlib import Path
from time import perf_counter

import numpy as np

from eval.exploitability import exploitability
from games.kuhn import Kuhn
from games.leduc import Leduc
from solvers.discounted import LADCFRTable
from solvers.registry import LABELS, make_solver, own_average_kind
from solvers.tree import build_tree

GAMES = {"kuhn": Kuhn, "leduc": Leduc}
DEFAULT_SOLVERS = ["cfr", "cfr-plus", "dcfr", "pcfr-plus", "hs-dcfr",
                   "hs-dcfr-g2", "gad-cfr", "lad-cfr"]
POLICY_KINDS = ("current", "avg_uniform", "avg_linear", "own")
COLUMNS = ["game", "spec", "solver", "label", "iteration", "nodes_visited",
           "training_seconds"] + [f"exploitability_{k}" for k in POLICY_KINDS]


def parse_spec(spec):
    """'lad-cfr:lam=0.2,tau=0.01' -> ('lad-cfr', {'lam': 0.2, 'tau': 0.01})."""
    name, _, rest = spec.partition(":")
    settings = {}
    for part in filter(None, rest.split(",")):
        key, value = part.split("=")
        settings[key] = int(value) if key == "n" else float(value)
    return name, settings


def spec_filename(spec):
    return spec.replace(":", "_").replace(",", "_").replace("=", "")


def log_checkpoints(total, count):
    """About `count` checkpoints spread evenly on a log scale.

    Round budgets (10, 30, 100, 300, 1000, ...) and the final iteration are
    always included so tables can compare every solver at exactly the same budget.
    """
    points = np.unique(np.round(np.logspace(0, np.log10(total), count)).astype(int))
    round_numbers = {b * m for b in (10, 100, 1000, 10000, 100000) for m in (1, 3)}
    return sorted(set(points.tolist()) | {b for b in round_numbers if b <= total} | {total})


def run_one(job):
    game_name, spec, total, checkpoints, out_dir = job
    name, settings = parse_spec(spec)
    if name not in LABELS:
        raise ValueError(f"unknown solver {name!r}")

    tree = build_tree(GAMES[game_name]())
    n = settings.get("n", total)  # HS-DCFR plans for the whole run unless told otherwise
    table, train_iteration = make_solver(
        name, n_iterations=n,
        lam=settings.get("lam", 0.05), tau=settings.get("tau", 0.05),
    )
    own_kind = own_average_kind(name)

    label = LABELS[name]
    if name.startswith("hs-dcfr"):
        label += f" n={n}"
    if name in ("lad-cfr", "gad-cfr") and settings:
        label += " " + ",".join(f"{k}={v:g}" for k, v in settings.items())

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{game_name}_{spec_filename(spec)}_T{total}"
    csv_path = out_dir / f"{stem}.csv"
    # For LAD/GAD we also save every infoset's progress p_I at each checkpoint.
    track_progress = isinstance(table, LADCFRTable)
    progress_rows = []

    checkpoint_set = set(checkpoints)
    seconds, nodes = 0.0, 0
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS)
        writer.writeheader()
        for iteration in range(1, total + 1):
            start = perf_counter()
            step = train_iteration(tree, table)
            seconds += perf_counter() - start
            nodes += step["nodes_visited"]
            if iteration not in checkpoint_set:
                continue

            row = {"game": game_name, "spec": spec, "solver": name, "label": label,
                   "iteration": iteration, "nodes_visited": nodes,
                   "training_seconds": round(seconds, 4)}
            for kind in POLICY_KINDS:
                policy = table.policy(own_kind if kind == "own" else kind)
                row[f"exploitability_{kind}"] = exploitability(tree, policy)
            writer.writerow(row)
            file.flush()

            if track_progress:
                for key, p in table.all_progress().items():
                    progress_rows.append({
                        "game": game_name, "spec": spec, "iteration": iteration,
                        "infoset": key, "progress": p,
                        "change_ewma": table.change_ewma.get(key, table.initial_change),
                    })

    if track_progress:
        with (out_dir / f"{stem}_progress.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(progress_rows[0]))
            writer.writeheader()
            writer.writerows(progress_rows)

    final = row["exploitability_own"]
    print(f"[{game_name}] {spec:28s} T={total}: exploitability {final:.3e} "
          f"({seconds:.0f}s) -> {csv_path}", flush=True)
    return str(csv_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--game", choices=GAMES, default="kuhn")
    parser.add_argument("--solvers", nargs="+", default=DEFAULT_SOLVERS)
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--num-checkpoints", type=int, default=60)
    parser.add_argument("--out-dir", type=Path, default=Path("results") / "compare")
    parser.add_argument("--jobs", type=int, default=1, help="solvers to run in parallel")
    args = parser.parse_args()

    checkpoints = log_checkpoints(args.iterations, args.num_checkpoints)
    jobs = [(args.game, spec, args.iterations, checkpoints, args.out_dir)
            for spec in args.solvers]
    if args.jobs > 1:
        with Pool(args.jobs) as pool:
            pool.map(run_one, jobs, chunksize=1)
    else:
        for job in jobs:
            run_one(job)


if __name__ == "__main__":
    main()
