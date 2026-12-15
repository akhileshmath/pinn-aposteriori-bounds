#!/usr/bin/env python3
"""Numerical checks of the statements proved in Section 3 (03_analysis.tex).

    python experiments/verify_theory.py

Four independent checks (NumPy only, no training, a few seconds):

  1. Proposition (non-controllability): closed forms for the family u_k on the unit square
        ||grad u_k||^2 = (pi c^2 / 2) coth(k pi),  ||g-u_k||^2_{L2} = c^2/(2k),  tangential energy = pi^2 c^2 k/2.
  2. Proposition (Laplace lifting, part ii): for R = 0 the ratio ||grad w_a|| / ||grad w_Delta|| is > 1
     for a non-constant coefficient, and <= sqrt(beta/alpha) (part i).  Mesh independent.
  3. Theorem (energy identity) with variable a: eta_a / ||e||_a -> 1 under refinement on a manufactured
     problem with non-zero residual AND non-zero boundary mismatch; two-sided bound and the Laplace bound hold.
  4. Aliasing: when the boundary mismatch oscillates at the mesh scale (k = n) the computed estimator
     is ~0 although the true error is not (Section 'Status of the computed estimator').
"""
import os
import sys
from typing import Dict, List, Sequence

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.a_energy.estimator import a_energy_estimator, estimator_from_vectors, true_error_a_quadrature  # noqa: E402
from src.a_energy.fem import assemble_stiffness, cell_average, residual_vector  # noqa: E402
from src.a_energy.mesh import unit_square_mesh  # noqa: E402

PI = np.pi
ALPHA, BETA = 1.0, 1.5                                   # range of a = 1 + 0.5 sin(pi x) sin(pi y)


def a_benchmark(p: np.ndarray) -> np.ndarray:
    return 1.0 + 0.5 * np.sin(PI * p[:, 0]) * np.sin(PI * p[:, 1])


# ------------------------------------------------------------------ 1. counterexample family
def uk_eval(k: int, c: float = 1.0):
    """Evaluator (u, grad u) of u_k = -(c/sqrt k) sin(k pi x) sinh(k pi (1-y)) / sinh(k pi), overflow-safe."""
    def ev(p):
        x, y = p[:, 0], p[:, 1]
        t = k * PI * (1.0 - y)
        denom = 1.0 - np.exp(-2.0 * k * PI)
        phi = (np.exp(t - k * PI) - np.exp(-t - k * PI)) / denom          # sinh(t)/sinh(k pi)
        dphi = -k * PI * (np.exp(t - k * PI) + np.exp(-t - k * PI)) / denom
        A = -c / np.sqrt(k)
        sx, cx = np.sin(k * PI * x), np.cos(k * PI * x)
        return A * sx * phi, np.stack([A * k * PI * cx * phi, A * sx * dphi], axis=1)
    return ev


def check_counterexample(ks: Sequence[int] = (1, 2, 3, 5, 8), c: float = 1.0) -> List[Dict[str, float]]:
    gx, gw = np.polynomial.legendre.leggauss(400)
    gx, gw = 0.5 * (gx + 1.0), 0.5 * gw
    pts = np.stack(np.meshgrid(gx, gx, indexing="ij"), axis=-1).reshape(-1, 2)
    w = np.outer(gw, gw).reshape(-1)
    xs = np.linspace(0.0, 1.0, 200001)
    rows = []
    for k in ks:
        _, g = uk_eval(k, c)(pts)
        energy = float(np.sum(w * np.sum(g**2, axis=1)))
        l2sq = float(np.trapezoid((c * k**-0.5 * np.sin(k * PI * xs)) ** 2, xs))
        tan = float(np.trapezoid((c * k**-0.5 * k * PI * np.cos(k * PI * xs)) ** 2, xs))
        rows.append(dict(k=k, energy=energy, energy_closed=PI * c**2 / 2 / np.tanh(k * PI),
                         l2sq=l2sq, l2sq_closed=c**2 / (2 * k), tan=tan, tan_closed=PI**2 * c**2 * k / 2))
    return rows


# ------------------------------------------------------------------ 2. Laplace vs a-harmonic lifting
LIFT_DATA = {"h=x": lambda p: p[:, 0], "h=y": lambda p: p[:, 1], "h=x+y": lambda p: p[:, 0] + p[:, 1],
             "h=x^2-y^2": lambda p: p[:, 0] ** 2 - p[:, 1] ** 2,
             "h=x^3-3xy^2": lambda p: p[:, 0] ** 3 - 3 * p[:, 0] * p[:, 1] ** 2}


def check_lifting_ratio(n: int = 64) -> Dict[str, float]:
    """||grad w_a|| / ||grad w_Delta|| for several harmonic boundary data (R = 0 construction)."""
    m = unit_square_mesh(n)
    Ka = assemble_stiffness(m, cell_average(m, a_benchmark, 4))
    K1 = assemble_stiffness(m, np.ones(m.tris.shape[0]))
    zero = np.zeros(m.n_nodes)
    out = {}
    for name, h in LIFT_DATA.items():
        d = np.zeros(m.n_nodes)
        d[m.boundary] = h(m.nodes[m.boundary])
        _, lift_a, wa = estimator_from_vectors(Ka, zero, d, m)
        _, _, wd = estimator_from_vectors(K1, zero, d, m)
        out[name] = float(np.sqrt(wa @ (K1 @ wa)) / np.sqrt(wd @ (K1 @ wd)))
        assert lift_a <= np.sqrt(wd @ (Ka @ wd)) + 1e-12      # minimality (Lemma, part ii)
    return out


# ------------------------------------------------------------------ 3. manufactured problem, variable a
def _manufactured():
    s = lambda p: (np.sin(PI * p[:, 0]), np.sin(PI * p[:, 1]), np.cos(PI * p[:, 0]), np.cos(PI * p[:, 1]))

    def u(p):
        sx, sy, _, _ = s(p)
        return sx * sy + p[:, 0] * (1 - p[:, 0]) * p[:, 1]

    def grad_u(p):
        sx, sy, cx, cy = s(p)
        return np.stack([PI * cx * sy + (1 - 2 * p[:, 0]) * p[:, 1], PI * sx * cy + p[:, 0] * (1 - p[:, 0])], axis=1)

    def f(p):
        sx, sy, cx, cy = s(p)
        gu = grad_u(p)
        lap = -2 * PI**2 * sx * sy - 2 * p[:, 1]
        a_x, a_y = 0.5 * PI * cx * sy, 0.5 * PI * sx * cy
        return -(a_x * gu[:, 0] + a_y * gu[:, 1] + a_benchmark(p) * lap)

    def uhat(p):
        x, y = p[:, 0], p[:, 1]
        pert = 0.03 * (1 + x) * np.cos(2 * y) + 0.02 * np.sin(3 * x) * y
        dpx = 0.03 * np.cos(2 * y) + 0.06 * np.cos(3 * x) * y
        dpy = -0.06 * (1 + x) * np.sin(2 * y) + 0.02 * np.sin(3 * x)
        g = grad_u(p)
        return u(p) + pert, np.stack([g[:, 0] + dpx, g[:, 1] + dpy], axis=1)

    return u, grad_u, f, uhat


def check_manufactured(ns: Sequence[int] = (16, 32, 64), ref_n: int = 128) -> Dict[str, object]:
    u, grad_u, f, uhat = _manufactured()
    ones = lambda p: np.ones(p.shape[0])
    ref = unit_square_mesh(ref_n)
    e_a = true_error_a_quadrature(ref, a_benchmark, grad_u, uhat, order=5)
    e_1 = true_error_a_quadrature(ref, ones, grad_u, uhat, order=5)
    rows = []
    for n in ns:
        m = unit_square_mesh(n)
        res = a_energy_estimator(m, a_benchmark, f, u, uhat, 4)
        K1 = assemble_stiffness(m, np.ones(m.tris.shape[0]))
        r = residual_vector(m, a_benchmark, f, uhat, 4)
        d = np.zeros(m.n_nodes)
        d[m.boundary] = u(m.nodes[m.boundary]) - uhat(m.nodes[m.boundary])[0]
        dual_d, _, wd = estimator_from_vectors(K1, r, d, m)
        gradw = float(np.sqrt(wd @ (K1 @ wd)))
        Ka = assemble_stiffness(m, cell_average(m, a_benchmark, 4))
        w_a_norm = float(np.sqrt(wd @ (Ka @ wd)))           # ||w||_a of the Laplace lifting w
        rows.append(dict(n=n, eta=res.eta, eff=res.eta / e_a,
                         # eta_Delta of Corollary 3.4: (alpha^-2 ||R||_{H^-1}^2 + alpha^-1 ||w||_a^2)^(1/2)
                         eta_delta=float(np.sqrt(dual_d**2 / ALPHA**2 + w_a_norm**2 / ALPHA)),
                         bound_laplace=float(np.sqrt(dual_d**2 / ALPHA**2 + (BETA / ALPHA) * gradw**2)),
                         bound_sum=float(dual_d / ALPHA + np.sqrt(BETA / ALPHA) * gradw),
                         bound_sum_factor1=float(dual_d / ALPHA + gradw)))
    return dict(err_a=e_a, err_grad=e_1, rows=rows)


# ------------------------------------------------------------------ 4. aliasing of boundary oscillations
def check_aliasing(n: int = 16, ks: Sequence[int] = (1, 2, 4, 8, None)) -> List[Dict[str, float]]:
    one = lambda p: np.ones(p.shape[0])
    zero = lambda p: np.zeros(p.shape[0])
    rows = []
    for k in ks:
        kk = n if k is None else k
        r = a_energy_estimator(unit_square_mesh(n), one, zero, zero, uk_eval(kk), 6)
        true = float(np.sqrt(PI / 2 / np.tanh(kk * PI)))
        rows.append(dict(n=n, k=kk, dual=r.dual_norm, lifting=r.lifting_norm, eta=r.eta, true=true, eff=r.eta / true))
    return rows


def main() -> None:
    print("== 1. counterexample u_k (c = 1): numerical vs closed form")
    for r in check_counterexample():
        print(f"  k={r['k']}: energy {r['energy']:.8f} / {r['energy_closed']:.8f} | L2^2 {r['l2sq']:.6f} / {r['l2sq_closed']:.6f}"
              f" | tangential^2 {r['tan']:.4f} / {r['tan_closed']:.4f}")
    print(f"\n== 2. ||grad w_a|| / ||grad w_Delta||, R = 0, a = 1 + 0.5 sin sin  (1 < ratio <= sqrt(beta/alpha) = {np.sqrt(BETA/ALPHA):.4f})")
    for n in (32, 64, 128):
        print(f"  n={n}: " + "  ".join(f"{k}: {v:.4f}" for k, v in check_lifting_ratio(n).items()))
    print("\n== 3. manufactured problem, variable a: eta_a / ||e||_a and bounds")
    out = check_manufactured((16, 32, 64, 128), ref_n=256)
    print(f"  reference ||e||_a = {out['err_a']:.6e}, ||grad e|| = {out['err_grad']:.6e}")
    for r in out["rows"]:
        print(f"  n={r['n']:4d}: eta_h/||e||_a = {r['eff']:.5f} | eta_Delta/||grad e|| = {r['eta_delta']/out['err_grad']:.3f}"
              f" | sum form/||grad e|| = {r['bound_sum']/out['err_grad']:.3f}"
              f" | sum-form(factor 1)/||grad e|| = {r['bound_sum_factor1']/out['err_grad']:.3f}")
    print("\n== 4. aliasing: computed eta vs true error, mismatch u_k on an n x n mesh")
    for n in (16, 32):
        for r in check_aliasing(n, (1, 2, 4, n // 2, None)):
            print(f"  n={r['n']:3d} k={r['k']:3d}: dual {r['dual']:.2e} lifting {r['lifting']:.3e} eta {r['eta']:.3e} true {r['true']:.4f} eta/true {r['eff']:.4f}")


if __name__ == "__main__":
    main()
