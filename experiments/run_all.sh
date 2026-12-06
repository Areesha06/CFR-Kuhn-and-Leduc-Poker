#!/usr/bin/env bash
# Reproduce every result in the report. Run from the repo root:
#     bash experiments/run_all.sh            (about 1 hour on 2 CPU cores)
# Then make the tables and plots:
#     python -m experiments.analyze
set -e
JOBS=${JOBS:-2}

# 1) Main comparison, averaging ablation, global-vs-local ablation and the
#    "anytime" test (HS-DCFR planned for 100, 1000 or 10000 iterations).
SOLVERS="cfr cfr-plus dcfr pcfr-plus hs-dcfr:n=10000 hs-dcfr:n=1000 hs-dcfr:n=100 hs-dcfr-g2:n=10000 gad-cfr lad-cfr"
for GAME in kuhn leduc; do
    python.exe -m experiments.compare --game $GAME --iterations 10000 --jobs $JOBS --solvers $SOLVERS
done

# 2) Sensitivity of LAD-CFR to its two settings, at 1000 iterations.
SWEEP=""
for LAM in 0.01 0.05 0.2; do
    for TAU in 0.01 0.05 0.2; do
        SWEEP="$SWEEP lad-cfr:lam=$LAM,tau=$TAU"
    done
done
for GAME in kuhn leduc; do
    python.exe -m experiments.compare --game $GAME --iterations 1000 --jobs $JOBS \
        --out-dir results/sweep --solvers $SWEEP
done
