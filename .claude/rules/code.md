---
paths:
  - "src/**"
  - "scripts/**"
---

# Code

## Module map

| Module | Owns | Lands in |
|---|---|---|
| `_typing.py` | PEP 695 aliases for optimistix's `fn(y, args)` convention: `Objective`, `Residuals` | #13 |
| `exceptions.py` | `ArgminaxError` and its subclasses `ValidationError` (also a `ValueError`) and `MissingExtraError` (also an `ImportError`) | #13 |
| `adjoint` | `KStep` and `OneStep` adjoints for a minimiser stopped early; `to_optimistix_adjoint` | Wave 1 (#15, #16) |
| `curvature` | Gauss–Newton curvature and the Laplace covariance Ŝ as gaussx operators; their low-rank and diagonal forms; perturbation sampling | Wave 1 (#17, #18) |
| `diagnose` | the averaging kernel, degrees of freedom for signal, information content, evidence at the minimum, the prior-precision search | Wave 2 (#20, #21) |
| `blr` | the Bayesian learning rule as optax `GradientTransformation`s that carry a Gaussian over the parameters in their state: `blr_diagonal`, `blr_full_rank`, `blr_low_rank`, `newton`, `ivon`; `blr_posterior` reads any of their states as a `Laplace`; `preconditioned_sgd` is the same step with a precision the caller fixes | Wave 5 (#59 to #63) |
| `bayesopt` | Bayesian optimisation behind a `Surrogate` protocol (anything with `predict(X) → (mean, variance)`): the acquisitions `expected_improvement`, `probability_of_improvement` and `lower_confidence_bound`, and the ask/tell loop `BayesOpt` that maximises them with an optimistix minimiser | jejjohnson/geostack#358 step 4 (#114) |
| `solve` | `GaussNewtonCG` (Gauss–Newton and Levenberg–Marquardt with an inner CG), `dual_solve`, `laplace_mode`, a Laplace posterior in u reported in x = g(u) through any map with `forward` and `inverse` (`push_forward`, `sample`) | Wave 3 (#23 to #26) |

## What it is built on

Each foundation brings a rule. Breaking one runs fine on your example and fails in someone else's pipeline or in CI.

| Foundation | The package uses it for | The rule it brings |
|---|---|---|
| **JAX** | every solve, curvature product and diagnostic | Traceable: static shapes, no Python control flow on traced values (no `if`, `while` or `break` on a traced condition; use `lax.while_loop`, `lax.cond`, `jnp.where`), no `float()` / `int()` / `.item()` on a traced value, no host RNG (`numpy.random`, `random`); randomness comes from a `key` argument. `jit`, `vmap` and `grad` agree with an eager call. |
| **Equinox** | solvers, adjoints, operators and results as `eqx.Module`s | Arrays are always leaves; configuration is `eqx.field(static=True)`. Field checks in `__check_init__`, checks on traced values with `eqx.error_if`. |
| **lineax** | linear solves, and the PSD tags on every curvature operator | Solve, never invert: no `jnp.linalg.inv`, and no dense `jnp.linalg.solve` in library code. A Gauss–Newton or Laplace operator carries `lx.positive_semidefinite_tag` (or `symmetric_tag`), and nothing claims PSD that is not. |
| **optimistix** | `minimise`, `least_squares`, `root_find`, the solver and adjoint protocols, `RESULTS` | argminax's solvers subclass optimistix's abstract solvers and its adjoints subclass `optx.AbstractAdjoint`; a non-converged solve is reported through `RESULTS`, never an exception. Check `solution.result` before trusting a gradient through the solve. |
| **gaussx** | structured operators, solves, log-determinants and one step's algebra | Curvature is returned as a gaussx operator and never formed densely in library code. |
| **optax** (the `optax` extra) | the `GradientTransformation` protocol, schedules and `optax.chain` for `argminax.blr` | A transform is an `init` / `update` pair of pure functions; its state is a `NamedTuple` of arrays, as optax states are (the one exception to "results are `eqx.Module`s"), and a step size may be an optax schedule of the step count. |
| **jaxtyping** | array annotations | Named dims from the shared vocabulary ("House style"): `state` for the optimisation variable x and anything indexed like it, `obs` for observation-space vectors, `residual` for stacked whitened residuals, `member` for Monte Carlo draws and Hutchinson probes, and `*state` for a state of any shape. |
| **einx** | reductions, contractions and rearranges on dense arrays | No `axis=`, `.T`, `reshape` or `[:, None]` on a dense array; a lineax or gaussx operator keeps its own methods (`.mv`, `.T`) and is never materialised to use einx. The one exception is an axis that can have size zero, which einx cannot reduce over or concatenate: use `jnp` there with a comment saying so (`argminax._src.blr._low_rank`). |
| **SciPy, hypothesis** (test group) | references for the nonlinear solvers; drawn problem sizes and seeds | Test oracles, not runtime dependencies: library code never imports them, and a bare install imports argminax without the test group (SciPy is installed anyway, as a dependency of JAX). |
| **pytest + `--doctest-modules`** | the suite and every docstring `Examples:` block | An example's expected output is what the code prints; a stale example is a failing test. |

## Reuse before you write

| You are about to write… | Use instead |
|---|---|
| A solve loop around `optx.minimise` internals, a hand-rolled BFGS or Newton | `optx.minimise`, `optx.least_squares` with an optimistix solver; `argminax.solve.GaussNewtonCG` for Gauss–Newton or Levenberg–Marquardt with a matrix-free inner CG |
| `jnp.linalg.solve`, `jnp.linalg.inv`, a hand-rolled CG | lineax (`lx.linear_solve` with `lx.CG`, `lx.Cholesky`, …) or the gaussx solve for the operator |
| A dense `K.T @ inv(S_eps) @ K + inv(S_a)` | `gaussx_linalg.gauss_newton_operator` (matrix-free and PSD-tagged) or `gaussx_linalg.gauss_newton_precision` for a small dense Jacobian; `argminax.curvature` builds Ŝ on them in Wave 1 (#17) |
| A log-determinant | gaussx (`gaussx_linalg.logdet` and the structured forms); `matfree` behind the `argminax[matfree]` extra for stochastic Lanczos quadrature |
| One Newton step | `gaussx_infer.newton_update` |
| One step of the Bayesian learning rule | `gaussx_infer.blr_diag_update` on the log-joint (the prior folded into the gradient and the Hessian). The full-rank transform writes its two-line step in `argminax._src.blr._full_rank._transform`, because it needs the mean that `gaussx_infer.blr_full_update` solves for and does not return, and an untagged solve for `newton`; its tests pin the step to `gaussx_infer.blr_full_update` |
| A curvature name (`"ggn"`, `"identity"`) or callable turned into C(μ, g), or into a factor G with C = G Gᵀ | `resolve_curvature`, `resolve_curvature_factor` and `psd_factor` in `argminax._src.blr._curvature` |
| A precision that is a diagonal plus a low-rank factor, and a solve with it | `gaussx_linalg.low_rank_plus_diag(d, U, psd=True)` and `gaussx_linalg.solve`, which uses the Woodbury identity |
| Newton's method inside an optax loop | `argminax.blr.newton`; for a solve to a tolerance, `argminax.solve.GaussNewtonCG` or an optimistix solver |
| The posterior of an optimiser state (a mean and a covariance, a sampler, a variance) | `argminax.blr.blr_posterior`, which returns a `Laplace`; then `Laplace.sample`, `marginal_variance` and `argminax.diagnose` |
| An Adam-like optimiser that also gives a variance | `argminax.blr.blr_diagonal`, `argminax.blr.ivon` |
| A gradient step preconditioned by a curvature you already have (a 3D-Var Hessian, a prior precision) | `argminax.blr.preconditioned_sgd`, or `scale_by_preconditioner` in an optax chain; the operator is factored once |
| An optax import, a step-size schedule lookup or an option check in a transform | `require_optax`, `step_size` and the `require_*` checks in `argminax._src.blr._optax` |
| Differentiating through a converged minimum | `optx.ImplicitAdjoint`; argminax adds `KStep` and `OneStep` only for a solver stopped early (Wave 1, #15) |
| A type for a cost or residual function | `Objective`, `Residuals` (`argminax._typing`) |
| A new exception for bad input or a missing extra | `ValidationError`, `MissingExtraError` |
| A linear-Gaussian test problem, a SciPy or finite-difference check, a sampling bound | the reference harness in `tests/_harness.py` (#14) |

## The contracts

Everything composes because it keeps these contracts; the tests in "What enforces them" check most of them.

### 1. Public functions and modules

- **Validate once, at the boundary.** A public function or module checks its static inputs (shapes, dtypes, option names) and raises `ValidationError` whose message names the argument: `'max_steps' must be a positive integer, got 0`. Static checks go in `__check_init__`; checks on traced arrays use `eqx.error_if`, so they survive `jit`. Internal helpers assume well-formed data.
- **Pure and traceable.** Never mutate an input. Every public function runs under `jit`, `vmap` and `grad` with static shapes, and none of them calls `jax.jit` itself: the caller jits once at the top.
- **Precision is the caller's.** Preserve the input dtype and never cast silently; create constants in the input's dtype (`jnp.asarray(c, dtype=x.dtype)`) or as Python scalars.
- **Documented.** Google-style docstring in the `python-style` layout: a one-line summary, the defining equation in Unicode (`eman-style-math`, no `$…$` in docstrings), `Algorithm:` for a function that implements a method, `Args:` (meaning and symbol, no type), `Returns:`, `Raises:` and an executable `Examples:` block whose outputs are shapes, `allclose` booleans or reprs, never raw floats.

### 2. Solvers and adjoints

- A solver is an optimistix solver: it subclasses `optx.AbstractMinimiser` or `optx.AbstractLeastSquaresSolver` (or another optimistix base) and is called through `optx.minimise` / `optx.least_squares`, never by its own entry point alone.
- An adjoint subclasses `optx.AbstractAdjoint` and works under any optimistix solve.
- Convergence is reported through `RESULTS` in the returned solution. A test that differentiates through a solve first asserts the solve converged.

### 3. Curvature and diagnostics

- Curvature is a gaussx (lineax) operator with the right structure tag, built matrix-free from `jax.linearize` and `jax.linear_transpose` of the residuals; library code never forms it densely.
- Every curvature or diagnostic equals its linear-Gaussian closed form (Rodgers 2000, chapter 2) to 1e-12 relative in float64, through the harness in `tests/_harness.py`.
- A stochastic estimate (Hutchinson traces, perturbation samples) is tested against a bound from its own sampling distribution, never a tolerance picked by eye ("Tests that assert on random draws").

### 4. Exceptions

- Every error derives from `ArgminaxError` **and** the closest standard-library exception, so `except ValueError` keeps working. A new error goes into `exceptions.py`, is exported, and joins the parametrised lists in `tests/test_exceptions.py`.

### The public API

- Logic lives in `argminax._src.<module>`; the public module only re-exports, from its own sorted `__all__`. The top-level `argminax.__all__` holds only the exceptions and `__version__`; both stay sorted (ruff's `RUF022` and `test_all_is_sorted_and_unique` agree on the order).
- A new public module joins `SUBMODULES` (a subpackage joins `SUBPACKAGES`) in `tests/test_public_api.py`, and gets its own page in `docs/api/` (a `::: argminax.<module>` block), a `nav` entry in `mkdocs.yml` and a row in `docs/api/index.md`; a name on an existing module's page is picked up by its `:::` block.
- Run `uv run poe capabilities` after any public API change.
- Link prose to the API by the public name (``[`ArgminaxError`](xref:api#argminax.ArgminaxError)``), see "Documentation".

## House style: Python

`python-style` is the house style. Its general rules:

- Python 3.12+, `from __future__ import annotations` in every module, type hints on every public function, `X | None` over `Optional`, specific exceptions with `raise … from …`, pure functions with side effects isolated and explicit.
- Every module opens with a docstring saying what it holds, in one or two sentences.
- Docstrings follow the layout in "The contracts" above; `Examples:` gives two or three cases (typical, edge, composition), each building its own small data, and `References:` names the paper when one defines the method.
- Comments go above the line, never beside it. A mathematical line has its Unicode equation above it (`# x̄ = (1/N) ∑ᵢ xᵢ`), a long function is split into stages with step headers (`# --- whiten ---`), and every other comment says why, not what.
- Names are descriptive (`posterior_precision`, not `Lam`); the symbol lives only in the equation comment.
- One operation per line, no nested calls that hide an intermediate result, 88 columns.
- One package base error; subclasses are named by what failed.
- Extract only real duplicates (code that must change together); code that merely looks alike stays separate.

Its JAX/Equinox rules apply when the package uses JAX: logic under `pkg/_src/` with public modules that only re-export, jaxtyping with the shared dim vocabulary, einx instead of `axis=` / `.T` / `reshape` / `[:, None]`, lineax for solves, arrays in `eqx.Module`s with `__check_init__` and `eqx.error_if`, `key` keyword-only and last, no silent dtype casts, `get_config()` / `from_config()`, and the four tests per public forward function (closed-form oracle, hypothesis properties, gradient check, transform invariance).

argminax uses JAX, so these rules apply in full. It keeps one departure from `python-style`: every error inherits the closest standard-library exception as well as the package base (an open question in `python-style`, settled here).

**CLIs and scripts** use `cyclopts` for arguments and `loguru` for output; never argparse, click, typer, progress `print`s or stdlib `logging`. For a repo script they are in the `dev` group already; for a package CLI they are runtime dependencies and need the usual discussion. argminax has no CLI. One exception remains: `scripts/capabilities.py` still uses `argparse` and `print`; move it over when you next change it (`scripts/build_docs.py` shows the pattern: a `cyclopts.App` with `@app.default`, and `loguru` for every message).
