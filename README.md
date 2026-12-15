# A posteriori error estimates for PINNs in the energy seminorm

Code, stored results and table/figure scripts for the manuscript

> A. Yadav, *Residual-Based A Posteriori Error Estimates for Physics-Informed Neural Networks
> in the Energy Seminorm*, submitted to Applied Numerical Mathematics.

The code computes, for a trained PINN $\hat u$ whose Dirichlet condition is enforced by a
penalty, the two terms of an exact identity for the energy error, and compares them with the
true error on benchmarks with known solutions.

---

## 1. What is proved

For $-\nabla\cdot(a\nabla u)=f$ in $\Omega$, $u=g$ on $\partial\Omega$, with
$0<\alpha\le a\le\beta$ a.e., let $e=u-\hat u$, $\|v\|_a^2=\int_\Omega a|\nabla v|^2$, and let
$w_a$ be the $a$-harmonic lifting of the boundary mismatch $g-\hat u$. Then
(Theorem 3.3 of the manuscript)

$$
\|e\|_a^2=\|R\|_{*,a}^2+\|w_a\|_a^2 ,
$$

where $\|R\|_{*,a}$ is the dual norm of the weak residual. Corollary 3.4 gives two-sided bounds
for $\|\nabla e\|$ and an upper bound that needs only Laplace solves; Corollary 3.6 is the
constant-coefficient case; Proposition 3.7 shows that the training loss can tend to zero while
the energy error does not.

These statements concern **exact** norms. The values computed by this code are finite element
**estimates** of those norms, not certified bounds.

## 2. What the code computes

On a conforming $\mathbb P_1$ mesh (`src/a_energy/`):

| Output field | Meaning |
|---|---|
| `dual_norm` ($\rho_h$) | discrete dual norm of the weak residual, $\rho_h^2=r_I^\top K_{II}^{-1}r_I$ |
| `lifting_norm` ($\lambda_h$) | energy of the discrete $a_h$-harmonic lifting of the nodal mismatch |
| `eta` ($\eta_h$) | $(\rho_h^2+\lambda_h^2)^{1/2}$, compared with the reference error `true_error_a` |

The reference error uses the exact solution and is used only for validation.

## 3. Benchmarks and stored runs

| Benchmark key | Problem | Runs |
|---|---|---|
| `poisson` | $a\equiv1$, unit square, smooth solution | 8 variants x 3 seeds |
| `variable_coefficient` | $a=1+\tfrac12\sin\pi x\sin\pi y$, unit square | 8 variants x 3 seeds |
| `l_shaped` | $a\equiv1$, L-shaped domain, corner singularity | 11 variants x 3 seeds |
| `high_contrast` | $a$ rising from 1 to 100 across a tanh layer at $x=\tfrac12$ | 4 variants x 10 seeds |

Variants (boundary weight, fixed boundary points, tangential penalty, hard BC, corner-refined
sampling) are defined in `configs/a_energy_variants.json`; network and training settings in
`configs/validated_benchmarks.json`.

Stored results (one JSON file per run; no weights):

```
results/a_energy_runs/runs/                    81 runs (Tables 1-5, Figures 1-3)
results/a_energy_high_contrast/runs/            4 runs, seed 0 (Tables 6-7)
results/a_energy_high_contrast_laptop/runs/    36 runs, seeds 1-9 (Tables 6-7)
results/paper/                                  JSON written by the table scripts
```

Each run file records its configuration, the PyTorch and NumPy versions and the git commit.
Seed 0 of the high-contrast benchmark was run with a different PyTorch build than seeds 1-9.

## 4. Reproducing the tables and figures

Python 3.10 or later with the packages in `requirements.txt`:

```bash
pip install -r requirements.txt
python -m pytest -q tests
```

From the stored run files (no training, seconds each):

```bash
python experiments/paper_artifacts_a.py      # Tables 1-4, Figures 1-3
python experiments/model_selection_a.py      # Table 5
python experiments/verify_theory.py          # checks of Section 5.8
```

Tables 6-7 also evaluate the Laplace-based bounds from the networks, so they need the weights
(Section 6) in `results/a_energy_high_contrast*/weights/`:

```bash
python experiments/high_contrast_a.py --runs results/a_energy_high_contrast results/a_energy_high_contrast_laptop
```

Retraining the networks (CPU, double precision; several hours):

```bash
python experiments/run_a.py --benchmarks poisson variable_coefficient --variants baseline wb1 wb100 sparse_bnd_16 sparse_bnd_64 tangent_g1 tangent_g10 hardbc --seeds 0 1 2 --out results/a_energy_runs
python experiments/run_a.py --benchmarks l_shaped --variants baseline wb1 wb100 sparse_bnd_16 sparse_bnd_64 tangent_g001 tangent_g01 tangent_g1 tangent_g10 corner_refined corner_interior_only --seeds 0 1 2 --out results/a_energy_runs
python experiments/run_a.py --benchmarks high_contrast --variants baseline wb100 tangent_g10 hardbc --seeds 0 1 2 3 4 5 6 7 8 9 --ladder 32 64 128 256 --out results/a_energy_high_contrast
```

Retrained networks are not bit-identical across PyTorch versions and hardware.

## 5. Repository layout

```
src/a_energy/     P1 mesh, assembly, estimator, reference errors, extrapolation
src/pinn/         network, sampling, Adam + L-BFGS training
src/benchmarks/   problem definitions and exact solutions
experiments/      run_a.py (train + evaluate), table/figure scripts, verify_theory.py
configs/          benchmark and variant settings
tests/            unit tests (pytest)
paper/            generated tables and figures
```

`experiments/run.py`, `experiments/paper_artifacts.py`, `results/validated_results.json` and
`results/weights/` belong to an earlier single-seed study and are not used in the manuscript.

## 6. Trained weights

The trained network weights (`*.pt`) are not stored in this repository. They will be archived
with the tagged release on Zenodo; the DOI will be added here.

## 7. Licence and citation

MIT licence (see `LICENSE`).

```bibtex
@misc{yadav2026aposteriori,
  title  = {Residual-Based A Posteriori Error Estimates for Physics-Informed Neural Networks in the Energy Seminorm},
  author = {Yadav, Akhilesh},
  year   = {2026},
  note   = {Submitted to Applied Numerical Mathematics}
}
```
