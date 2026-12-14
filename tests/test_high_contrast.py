"""High-contrast benchmark: coefficient range, boundary data and source consistency."""
import numpy as np
import torch

from src.benchmarks import get_supported_benchmarks


def test_high_contrast_coefficient_and_data():
    b = get_supported_benchmarks()["high_contrast"]
    torch.manual_seed(0)
    x = torch.rand(20000, 2, dtype=torch.float64)
    a = b.diffusion_coeff(x)
    assert float(a.min()) > b.coercivity_constant - 1e-12
    assert float(a.max()) < b.coefficient_upper_bound + 1e-12
    assert b.coefficient_upper_bound / b.coercivity_constant == 100.0
    # g = 0 = u on the boundary of the unit square
    t = torch.rand(200, 1, dtype=torch.float64)
    edges = torch.cat([torch.cat([t, 0 * t], 1), torch.cat([t, 1 + 0 * t], 1),
                       torch.cat([0 * t, t], 1), torch.cat([1 + 0 * t, t], 1)])
    assert float(b.exact_solution(edges).abs().max()) < 1e-12
    assert float(b.boundary_condition(edges).abs().max()) == 0.0
    # f = -div(a grad u) checked against a central finite difference of the flux
    h = 1e-5
    p = torch.tensor([[0.47, 0.31], [0.52, 0.66], [0.2, 0.8]], dtype=torch.float64)

    def flux(q, i):
        return (b.diffusion_coeff(q) * b.exact_gradient(q)[:, i:i + 1]).reshape(-1)

    div = 0.0
    for i in range(2):
        e = torch.zeros(1, 2, dtype=torch.float64)
        e[0, i] = h
        div = div + (flux(p + e, i) - flux(p - e, i)) / (2 * h)
    assert np.allclose(b.source_term(p).reshape(-1).numpy(), (-div).numpy(), rtol=1e-6, atol=1e-6)
