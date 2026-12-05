"""Acquisition functions: how much a candidate run is worth, from μ_c and σ_c².

Each takes the surrogate's predictive mean μ_c and variance σ_c² of the cost
at M candidate points, and the best cost c⋆ seen so far, and returns a score
that the loop maximises. They are the closed forms of Garnett (2023, chapter
7), written so that a candidate with σ_c = 0 (a point already run, under a
noise-free surrogate) gets a finite score and a finite gradient.
"""

from __future__ import annotations

import jax.numpy as jnp
from jax.scipy.stats import norm
from jaxtyping import Array, ArrayLike, Float


__all__ = [
    "expected_improvement",
    "lower_confidence_bound",
    "probability_of_improvement",
]


def _standardised_improvement(
    mean: Float[ArrayLike, " M"],
    variance: Float[ArrayLike, " M"],
    best: Float[ArrayLike, ""],
) -> tuple[Float[Array, " M"], Float[Array, " M"], Float[Array, " M"], Array]:
    """Return z = c⋆ − μ_c, σ_c, γ = z / σ_c and where σ_c is above zero.

    γ is computed with σ_c replaced by 1 where σ_c is zero, so neither γ nor
    its gradient is ever infinite or NaN (the double-``where`` pattern).
    """
    mean = jnp.asarray(mean)
    std, positive = _safe_std(variance)
    improvement = jnp.asarray(best) - mean
    safe_std = jnp.where(positive, std, 1.0)
    return improvement, std, improvement / safe_std, positive


def _safe_std(variance: Float[ArrayLike, " M"]) -> tuple[Float[Array, " M"], Array]:
    """Return σ_c = √max(σ_c², 0) and where it is above zero.

    √ has an infinite derivative at zero, so the root is taken of 1 where σ_c
    is zero and replaced by 0 after (the double-``where`` pattern), so the
    gradient in σ_c² is then finite everywhere.
    """
    variance = jnp.asarray(variance)
    # no absolute floor: the costs are in the caller's units, so σ_c = 1e-13
    # may be real uncertainty; only σ_c² ≤ 0 (round-off) is treated as zero
    positive = variance > 0.0
    std = jnp.sqrt(jnp.where(positive, variance, 1.0))
    return jnp.where(positive, std, 0.0), positive


def expected_improvement(
    mean: Float[ArrayLike, " M"],
    variance: Float[ArrayLike, " M"],
    best: Float[ArrayLike, ""],
) -> Float[Array, " M"]:
    """Return the expected improvement over the best cost so far.

        EI(θ) = (c⋆ − μ_c) Φ(γ) + σ_c φ(γ) = σ_c (γ Φ(γ) + φ(γ)),  γ = (c⋆ − μ_c) / σ_c

    Φ and φ are the standard normal distribution and density functions. It is
    computed as σ_c (γ Φ(γ) + φ(γ)), which has no cancellation for large
    negative γ, and is max(c⋆ − μ_c, 0) where σ_c = 0.

    Args:
        mean: The predictive mean μ_c of the cost at M candidates.
        variance: Its predictive variance σ_c²; negative round-off is
            clipped to zero.
        best: c⋆, the lowest cost observed so far.

    Returns:
        EI at each candidate, non-negative; larger is better.

    Examples:
        >>> import jax.numpy as jnp
        >>> mean, variance = jnp.array([0.0, 1.0, 0.0]), jnp.array([1.0, 0.0, 0.0])
        >>> ei = expected_improvement(mean, variance, 0.5)
        >>> ei.shape
        (3,)
        >>> bool(
        ...     jnp.allclose(ei[1:], jnp.array([0.0, 0.5]))
        ... )  # σ_c = 0: max(c⋆ − μ_c, 0)
        True
    """
    improvement, std, gamma, positive = _standardised_improvement(mean, variance, best)
    spread = std * (gamma * norm.cdf(gamma) + norm.pdf(gamma))
    return jnp.where(positive, spread, jnp.maximum(improvement, 0.0))


def probability_of_improvement(
    mean: Float[ArrayLike, " M"],
    variance: Float[ArrayLike, " M"],
    best: Float[ArrayLike, ""],
) -> Float[Array, " M"]:
    """Return the probability that a run improves on the best cost so far.

        PI(θ) = Φ(γ),  γ = (c⋆ − μ_c) / σ_c

    Where σ_c = 0 it is 1 if μ_c < c⋆ and 0 otherwise.

    Args:
        mean: The predictive mean μ_c of the cost at M candidates.
        variance: Its predictive variance σ_c²; negative round-off is
            clipped to zero.
        best: c⋆, the lowest cost observed so far.

    Returns:
        PI at each candidate, in [0, 1]; larger is better.

    Examples:
        >>> import jax.numpy as jnp
        >>> pi = probability_of_improvement(jnp.array([0.0]), jnp.array([1.0]), 0.0)
        >>> bool(jnp.allclose(pi, 0.5))  # μ_c = c⋆: a fair coin
        True
    """
    improvement, _, gamma, positive = _standardised_improvement(mean, variance, best)
    return jnp.where(positive, norm.cdf(gamma), (improvement > 0).astype(gamma.dtype))


def lower_confidence_bound(
    mean: Float[ArrayLike, " M"],
    variance: Float[ArrayLike, " M"],
    best: Float[ArrayLike, ""] | None = None,
    *,
    beta: float,
) -> Float[Array, " M"]:
    """Return the lower confidence bound on the cost, negated so it is maximised.

        −LCB(θ) = √β σ_c − μ_c,  LCB(θ) = μ_c − √β σ_c

    The bound itself is minimised; it is returned with its sign flipped so
    that, like `expected_improvement` and `probability_of_improvement`, a
    larger value is a better candidate and `BayesOpt` can maximise any of the
    three. β ≥ 0 trades exploration (large β) against exploitation (β = 0).
    ``best`` is accepted and ignored, so ``functools.partial(
    lower_confidence_bound, beta=4.0)`` fits the loop's acquisition slot.

    Args:
        mean: The predictive mean μ_c of the cost at M candidates.
        variance: Its predictive variance σ_c²; negative round-off is
            clipped to zero.
        best: Ignored.
        beta: β, the weight on the standard deviation.

    Returns:
        √β σ_c − μ_c at each candidate; larger is better.

    Examples:
        >>> import jax.numpy as jnp
        >>> lcb = lower_confidence_bound(
        ...     jnp.array([1.0]), jnp.array([4.0]), beta=1.0
        ... )
        >>> bool(jnp.allclose(lcb, 1.0))  # √1 · 2 − 1
        True
    """
    del best
    std, _ = _safe_std(variance)
    return jnp.sqrt(beta) * std - jnp.asarray(mean)
