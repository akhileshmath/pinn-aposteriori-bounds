"""Locks in the numerical claims quoted in Section 3 (see experiments/verify_theory.py)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments import verify_theory as vt  # noqa: E402


def test_counterexample_closed_forms():
    for r in vt.check_counterexample(ks=(1, 2, 5)):
        assert abs(r["energy"] - r["energy_closed"]) < 1e-7
        assert abs(r["l2sq"] - r["l2sq_closed"]) < 1e-8
        assert abs(r["tan"] - r["tan_closed"]) < 1e-6
        assert r["energy"] >= np.pi / 2 - 1e-9    # the lower bound pi c^2 / 2 (c = 1), up to quadrature round-off


def test_laplace_lifting_factor_one_fails_but_is_bounded():
    for ratio in vt.check_lifting_ratio(32).values():
        assert 1.0 < ratio <= np.sqrt(vt.BETA / vt.ALPHA) + 1e-12      # Prop. (ii) and (i)
    r32, r64 = vt.check_lifting_ratio(32), vt.check_lifting_ratio(64)
    for k in r32:
        assert abs(r32[k] - r64[k]) < 5e-3                            # mesh independent: a continuum effect


def test_energy_identity_variable_a_and_bounds():
    out = vt.check_manufactured((16, 32), ref_n=64)
    for row in out["rows"]:
        assert abs(row["eff"] - 1.0) < 2e-3                           # Theorem: eta_a = ||e||_a
        assert row["eta"] / np.sqrt(vt.BETA) <= out["err_grad"] * (1 + 1e-3)   # two-sided bound
        assert out["err_grad"] <= row["eta"] / np.sqrt(vt.ALPHA) * (1 + 1e-3)
        assert out["err_grad"] <= row["bound_laplace"] * (1 + 1e-3)             # Prop. (i)
        assert out["err_grad"] <= row["eta_delta"] * (1 + 1e-3)                 # eta_Delta, Cor. 3.4
        assert row["eta_delta"] <= row["bound_sum"] * (1 + 1e-12)


def test_aliasing_at_mesh_scale():
    rows = {r["k"]: r for r in vt.check_aliasing(16, (2, None))}
    assert rows[16]["eta"] < 1e-6 and rows[16]["true"] > 1.0          # invisible to the nodal lifting
    assert abs(rows[2]["eff"] - 1.0) < 0.05                           # resolved oscillation is fine
