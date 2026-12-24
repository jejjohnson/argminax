# API Reference

Everything listed in `argminax.__all__` is importable from the top level, and each area of the library is a public module that re-exports its private implementation in `argminax._src`:

```python
import argminax as amx

amx.ArgminaxError  # the base of every argminax error
```

The [capability index](capabilities.md) lists every public name on one page, with a one-line summary each, together with the public API of JAX, Equinox, lineax, optimistix and gaussx.

## Modules

| Module | Contents |
|---|---|
| [Adjoints](adjoint.md) | `KStep`, `OneStep`, `safe_implicit_adjoint`, `to_optimistix_adjoint` |
| [Bayesian optimisation](bayesopt.md) | `BayesOpt`, `BayesOptState`, `BayesOptResult`, `Surrogate`, `Acquisition`, `expected_improvement`, `probability_of_improvement`, `lower_confidence_bound` |
| [Bayesian learning rule](blr.md) | `blr_diagonal`, `blr_full_rank`, `blr_low_rank`, `newton`, `ivon`, `blr_posterior`, `BLRDiagonalState`, `BLRFullRankState`, `BLRLowRankState`, `IVONState` |
| [Curvature](curvature.md) | `Laplace`, `gauss_newton`, `push_forward`, `marginal_variance`, `VarianceEstimate`, `low_rank`, `sample_by_perturbation` |
| [Diagnostics](diagnose.md) | `averaging_kernel`, `condition_number`, `degrees_of_freedom`, `information_content`, `evidence`, `optimize_prior_precision`, `TraceEstimate` |
| [Solvers](solve.md) | `GaussNewtonCG`, `dual_solve`, `incremental_dual_solve`, `DualSolution`, `Reparametrisation`, `push_forward`, `sample`, `TolerantLinearSolver` |
| [Type aliases](typing.md) | `Objective`, `Residuals` |
| [Exceptions](exceptions.md) | `ArgminaxError`, `ValidationError`, `MissingExtraError` |

## Package overview

::: argminax
    options:
      members: false
      show_root_heading: false
      show_source: false
