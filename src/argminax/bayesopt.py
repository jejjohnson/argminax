"""Bayesian optimisation for costly, gradient-free or noisy costs.

A run that takes minutes or has no gradient cannot use the solvers in
`argminax.solve` well. Bayesian optimisation fits a surrogate with a predictive
variance to the runs so far and runs next where an acquisition says improvement
is most likely. The loop needs only the surrogate's mean and variance, so it
takes any `Surrogate`; pyrox-gp's ``surrogate_fit`` gives a Gaussian process.

| Name | What it gives you |
|---|---|
| `BayesOpt` | the ask/tell loop over a box, and `BayesOpt.run` for a Python cost |
| `BayesOptState`, `BayesOptResult` | the runs so far; the best run and the history |
| `Surrogate` | the protocol: ``predict(X) → (mean, variance)`` |
| `Acquisition` | the type of a score of (μ_c, σ_c², c⋆) that the loop maximises |
| `expected_improvement` | EI = σ_c (γ Φ(γ) + φ(γ)), γ = (c⋆ − μ_c) / σ_c |
| `probability_of_improvement` | PI = Φ(γ) |
| `lower_confidence_bound` | √β σ_c − μ_c, the bound μ_c − √β σ_c negated |
"""

from __future__ import annotations

from argminax._src.bayesopt import (
    Acquisition,
    BayesOpt,
    BayesOptResult,
    BayesOptState,
    Surrogate,
    expected_improvement,
    lower_confidence_bound,
    probability_of_improvement,
)


__all__ = [
    "Acquisition",
    "BayesOpt",
    "BayesOptResult",
    "BayesOptState",
    "Surrogate",
    "expected_improvement",
    "lower_confidence_bound",
    "probability_of_improvement",
]
