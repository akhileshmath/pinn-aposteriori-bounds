#!/usr/bin/env python3
"""Model selection without the exact solution: does the a-energy estimator rank trained networks
by their true energy error better than the training loss does?

    python experiments/model_selection_a.py --runs results/a_energy_runs

Reads only the stored per-run JSON files (no training, no evaluation).  For every benchmark, all
trained networks of that benchmark (all variants and seeds) are compared.  Criteria:

  eta_fine     computed estimator on the finest mesh of the ladder
  eta_coarse   computed estimator on the coarsest mesh of the ladder (cheap)
  loss         standard PINN loss  L_res + 10 L_BC  on a FIXED uniform sample, identical for all
               networks (the training losses themselves differ between variants, so they are not
               comparable)
  loss_res     residual part of that loss only
  loss_bc      boundary part of that loss only

Reported per benchmark and criterion:
  spearman     Spearman rank correlation with the true error ||e||_a
  pairs        fraction of network pairs ordered as by the true error
  regret       true error of the network picked by the criterion / smallest true error
Outputs: paper/tables/a_model_selection.tex and results/paper/a_model_selection.json
"""
import argparse
import itertools
import json
import os
import sys

import numpy as np
from scipy.stats import spearmanr

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from experiments.run_a import load_runs  # noqa: E402

BENCH = [("poisson", "Poisson"), ("variable_coefficient", "Variable coefficient"), ("l_shaped", "L-shaped")]
CRIT = [
    ("eta_fine", r"$\eta_h$, finest mesh"),
    ("eta_coarse", r"$\eta_h$, coarsest mesh"),
    ("loss", r"loss $\mathcal L_{\mathrm{res}}+10\,\mathcal L_{\mathrm{BC}}$"),
    ("loss_res", r"$\mathcal L_{\mathrm{res}}$ only"),
    ("loss_bc", r"$\mathcal L_{\mathrm{BC}}$ only"),
]
W_B = 10.0


def criteria(run):
    ev, fs = run["evaluation"], run["fixed_sample"]
    return {
        "true": ev["true_error_a"],
        "eta_fine": ev["levels"][-1]["eta"],
        "eta_coarse": ev["levels"][0]["eta"],
        "loss": fs["residual_loss"] + W_B * fs["boundary_loss"],
        "loss_res": fs["residual_loss"],
        "loss_bc": fs["boundary_loss"],
    }


def pair_accuracy(x, y):
    good = tot = 0
    for i, j in itertools.combinations(range(len(x)), 2):
        if y[i] == y[j]:
            continue
        tot += 1
        if x[i] == x[j]:
            good += 0.5
        elif (x[i] < x[j]) == (y[i] < y[j]):
            good += 1
    return good / tot if tot else float("nan")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=os.path.join(PROJECT_ROOT, "results", "a_energy_runs"))
    ap.add_argument("--table", default=os.path.join(PROJECT_ROOT, "paper", "tables", "a_model_selection.tex"))
    ap.add_argument("--json", default=os.path.join(PROJECT_ROOT, "results", "paper", "a_model_selection.json"))
    args = ap.parse_args(argv)

    runs = load_runs(args.runs)
    out = {}
    lines = [r"\begin{tabular}{llrrrr}", r"\toprule",
             r"Benchmark & Criterion & Networks & Spearman $\rho$ & Pairs ordered (\%) & Regret \\", r"\midrule"]
    for bi, (key, label) in enumerate(BENCH):
        rows = [criteria(r) for r in runs if r["benchmark"] == key]
        ids = [r["id"] for r in runs if r["benchmark"] == key]
        true = np.array([r["true"] for r in rows])
        best = float(true.min())
        out[key] = {"n": len(rows), "best_true": best, "best_id": ids[int(true.argmin())]}
        for ci, (c, clabel) in enumerate(CRIT):
            x = np.array([r[c] for r in rows])
            rho = float(spearmanr(x, true).correlation)
            pa = pair_accuracy(x, true)
            pick = int(np.argmin(x))
            regret = float(true[pick] / best)
            out[key][c] = {"spearman": rho, "pair_accuracy": pa, "regret": regret, "picked": ids[pick]}
            name = label if ci == 0 else ""
            nn = str(len(rows)) if ci == 0 else ""
            lines.append(f"{name} & {clabel} & {nn} & {rho:.2f} & {100 * pa:.0f} & {regret:.2f} \\\\")
        if bi < len(BENCH) - 1:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    os.makedirs(os.path.dirname(args.table), exist_ok=True)
    with open(args.table, "w", encoding="utf-8") as h:
        h.write("\n".join(lines) + "\n")
    os.makedirs(os.path.dirname(args.json), exist_ok=True)
    with open(args.json, "w", encoding="utf-8") as h:
        json.dump(out, h, indent=2)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
