#!/usr/bin/env python3
"""High-contrast study: how sharp are the bounds of Corollary 3.4 when beta/alpha = 100?

    python experiments/high_contrast_a.py --runs results/a_energy_high_contrast

Reads the stored runs and weights written by
    python experiments/run_a.py --benchmarks high_contrast --variants baseline wb100 tangent_g10 hardbc \
        --seeds 0 1 2 --ladder 32 64 128 256 --out results/a_energy_high_contrast
and, for every network, evaluates on the finest mesh of its ladder (P1, same quadrature as the main study):

  eta_h        a-energy estimator (Theorem 3.2), compared with the true ||e||_a
  lap_bound    eta_a = (alpha^-2 ||R||_{H^-1}^2 + alpha^-1 ||w||_a^2)^(1/2) with the LAPLACE lifting w
               (Corollary 3.4, upper bound of ||grad e||)
  sum_bound    alpha^-1 ||R||_{H^-1} + sqrt(beta/alpha) ||grad w||          (Corollary 3.4)
  sum_naive    alpha^-1 ||R||_{H^-1} + ||grad w||   (no proof; reported for comparison)
  interval     [eta_h / sqrt(beta), eta_h / sqrt(alpha)]  (two-sided bound of ||grad e||)
All ratios are taken against the true unweighted error ||grad e|| unless stated otherwise.
Outputs paper/tables/a_high_contrast.tex and results/paper/a_high_contrast.json.
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from experiments.run_a import load_runs  # noqa: E402

VARIANT_LABEL = {"baseline": r"baseline ($w_b{=}10$)", "wb100": r"$w_b{=}100$",
                 "tangent_g10": r"tangential, $\gamma{=}10$", "hardbc": "hard BC"}
ORDER = ["baseline", "wb100", "tangent_g10", "hardbc"]


def evaluate_run(run, runs_dir):
    import torch

    from src.a_energy.estimator import estimator_from_vectors
    from src.a_energy.fem import assemble_stiffness, cell_average, residual_vector
    from src.a_energy.mesh import unit_square_mesh
    from src.a_energy.torch_bridge import make_callables
    from src.benchmarks import get_supported_benchmarks
    from src.pinn.model import PINNNetwork

    bench = get_supported_benchmarks()[run["benchmark"]]
    torch.set_default_dtype(torch.float64)
    net = PINNNetwork(**run["config"]["network"])
    net.load_state_dict(torch.load(os.path.join(runs_dir, "weights", run["id"] + ".pt"), map_location="cpu"))
    net = net.to(torch.float64).eval()
    c = make_callables(net, bench)
    alpha, beta = float(bench.coercivity_constant), float(bench.coefficient_upper_bound)

    n = run["ladder"][-1]
    mesh = unit_square_mesh(n)
    Ka = assemble_stiffness(mesh, cell_average(mesh, c["a_fun"], 4))
    K1 = assemble_stiffness(mesh, np.ones(mesh.tris.shape[0]))
    r = residual_vector(mesh, c["a_fun"], c["f_fun"], c["uhat_eval"], 4)
    d = np.zeros(mesh.n_nodes)
    xb = mesh.nodes[mesh.boundary]
    d[mesh.boundary] = c["g_fun"](xb) - c["uhat_eval"](xb)[0]

    dual_a, lift_a, _ = estimator_from_vectors(Ka, r, d, mesh)
    dual_1, grad_w, w1 = estimator_from_vectors(K1, r, d, mesh)
    w_a_norm = float(np.sqrt(max(w1 @ (Ka @ w1), 0.0)))      # ||w||_a of the LAPLACE lifting
    eta_h = float(np.hypot(dual_a, lift_a))

    ev = run["evaluation"]
    e_a, e_1 = float(ev["true_error_a"]), float(ev["true_error_grad"])
    lap_bound = float(np.sqrt(dual_1**2 / alpha**2 + w_a_norm**2 / alpha))
    return {
        "id": run["id"], "benchmark": run["benchmark"], "variant": run["variant"], "seed": run["seed"], "n": n,
        "alpha": alpha, "beta": beta, "true_a": e_a, "true_grad": e_1,
        "eta_h": eta_h, "eta_h_over_true_a": eta_h / e_a,
        "eta_h_stored_finest": ev["levels"][-1]["eta"],
        "residual_share_pct": 100.0 * dual_a**2 / eta_h**2 if eta_h > 0 else float("nan"),
        "lap_bound_over_true": lap_bound / e_1,
        "sum_bound_over_true": (dual_1 / alpha + np.sqrt(beta / alpha) * grad_w) / e_1,
        "sum_naive_over_true": (dual_1 / alpha + grad_w) / e_1,
        "interval_low_over_true": eta_h / np.sqrt(beta) / e_1,
        "interval_high_over_true": eta_h / np.sqrt(alpha) / e_1,
        "ref_self_convergence_rel": ev.get("ref_self_convergence_rel"),
        "extrapolated_over_true_a": run["extrapolation"].get("limit_over_true"),
        "dual_a": ev["levels"][-1]["dual_norm"], "lifting_a": ev["levels"][-1]["lifting_norm"],
        "bnd_l2": ev["boundary"]["l2"],
        "fixed_res_loss": run["fixed_sample"]["residual_loss"],
        "fixed_bnd_loss": run["fixed_sample"]["boundary_loss"],
    }


def fmt(vals, digits=3):
    v = np.array(vals, dtype=float)
    return f"${v.mean():.{digits}f}\\pm{v.std(ddof=1):.{digits}f}$" if len(v) > 1 else f"${v.mean():.{digits}f}$"


def fmt_sci(vals):
    v = np.array(vals, dtype=float)
    m = v.mean()
    e = int(np.floor(np.log10(abs(m)))) if m != 0 else 0
    if len(v) < 2:
        return f"${m / 10**e:.2f}\\,\\times\\!10^{{{e}}}$"
    s = v.std(ddof=1)
    return f"${m / 10**e:.2f}\\pm{s / 10**e:.2f}\\,\\times\\!10^{{{e}}}$"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=[os.path.join(PROJECT_ROOT, "results", "a_energy_high_contrast")],
                    help="one or more run folders (each with runs/ and weights/)")
    ap.add_argument("--table", default=os.path.join(PROJECT_ROOT, "paper", "tables", "a_high_contrast.tex"))
    ap.add_argument("--split-table", default=os.path.join(PROJECT_ROOT, "paper", "tables", "a_high_contrast_split.tex"))
    ap.add_argument("--json", default=os.path.join(PROJECT_ROOT, "results", "paper", "a_high_contrast.json"))
    args = ap.parse_args(argv)

    rows = [evaluate_run(r, d) for d in args.runs for r in load_runs(d)]
    by = defaultdict(list)
    for row in rows:
        by[(row["benchmark"], row["variant"])].append(row)

    lines = [r"\begin{tabular}{rlrrrrrr}", r"\toprule",
             r"$\beta/\alpha$ & Variant & $\|e\|_a$ & $\eta_h/\|e\|_a$ & $100\,\rho_h^2/\eta_h^2$ & "
             r"$\eta_h/(\sqrt{\alpha}\|\nabla e\|)$ & $\eta_\Delta/\|\nabla e\|$ & "
             r"$\eta_\Sigma/\|\nabla e\|$ \\",
             r"\midrule"]
    summary = {}
    for key in sorted({k[0] for k in by}, key=lambda k: by[(k, next(v for v in ORDER if (k, v) in by))][0]["beta"]):
      for v in ORDER:
        rs = by.get((key, v), [])
        if not rs:
            continue
        lines.append(" & ".join([
            f"{rs[0]['beta'] / rs[0]['alpha']:g}", VARIANT_LABEL[v], fmt_sci([x["true_a"] for x in rs]),
            fmt([x["eta_h_over_true_a"] for x in rs], 4), fmt([x["residual_share_pct"] for x in rs], 1),
            fmt([x["interval_high_over_true"] for x in rs], 2), fmt([x["lap_bound_over_true"] for x in rs], 2),
            fmt([x["sum_bound_over_true"] for x in rs], 2)]) + r" \\")
        summary[f"{key}/{v}"] = {k: [x[k] for x in rs] for k in rs[0] if isinstance(rs[0][k], (int, float))}
    lines += [r"\bottomrule", r"\end{tabular}"]
    os.makedirs(os.path.dirname(args.table), exist_ok=True)
    with open(args.table, "w", encoding="utf-8") as h:
        h.write("\n".join(lines) + "\n")
    # second table: error split, boundary mismatch and fixed-sample losses (values stored by run_a.py)
    split = [r"\begin{tabular}{rlrrrrrr}", r"\toprule",
             r"$\beta/\alpha$ & Variant & $\rho_h$ & $\lambda_h$ & $\|g-\hat u\|_{L^2(\Gamma)}$ & "
             r"$\max|\eta_h/\|e\|_a-1|$ & $\mathcal L_{\mathrm{res}}$ & $\mathcal L_{\mathrm{BC}}$ \\",
             r"\midrule"]
    for key in sorted({k[0] for k in by}, key=lambda k: by[(k, next(v for v in ORDER if (k, v) in by))][0]["beta"]):
        for v in ORDER:
            rs = by.get((key, v), [])
            if not rs:
                continue
            dev = max(abs(x["eta_h_over_true_a"] - 1.0) for x in rs)
            cells = [f"{rs[0]['beta'] / rs[0]['alpha']:g}", VARIANT_LABEL[v],
                     fmt_sci([x["dual_a"] for x in rs])]
            for k in ("lifting_a", "bnd_l2", None, "fixed_res_loss", "fixed_bnd_loss"):
                if k is None:
                    e = int(np.floor(np.log10(dev))) if dev > 0 else 0
                    cells.append(f"${dev / 10**e:.1f}\\,\\times\\!10^{{{e}}}$")
                elif max(abs(x[k]) for x in rs) == 0.0:
                    cells.append("$0$")
                else:
                    cells.append(fmt_sci([x[k] for x in rs]))
            split.append(" & ".join(cells) + r" \\")
    split += [r"\bottomrule", r"\end{tabular}"]
    with open(args.split_table, "w", encoding="utf-8") as h:
        h.write("\n".join(split) + "\n")
    os.makedirs(os.path.dirname(args.json), exist_ok=True)
    with open(args.json, "w", encoding="utf-8") as h:
        json.dump({"runs": rows, "by_variant": summary}, h, indent=2, default=float)
    for row in rows:
        print({k: (round(val, 5) if isinstance(val, float) else val) for k, val in row.items()})


if __name__ == "__main__":
    main()
