"""The acquisitions against their closed forms, at σ_c = 0 and under transforms."""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.stats import norm

from argminax.bayesopt import (
    expected_improvement,
    lower_confidence_bound,
    probability_of_improvement,
)


MEAN = jnp.array([-1.0, 0.0, 0.3, 2.0, 5.0])
VARIANCE = jnp.array([0.5, 1.0, 0.01, 4.0, 0.2])
BEST = 0.25


def _closed_form_ei(mean, variance, best):
    std = np.sqrt(variance)
    gamma = (best - mean) / std
    return (best - mean) * norm.cdf(gamma) + std * norm.pdf(gamma)


def test_expected_improvement_matches_its_closed_form() -> None:
    got = expected_improvement(MEAN, VARIANCE, BEST)
    want = _closed_form_ei(np.asarray(MEAN), np.asarray(VARIANCE), BEST)
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-15)


def test_probability_of_improvement_matches_its_closed_form() -> None:
    got = probability_of_improvement(MEAN, VARIANCE, BEST)
    want = norm.cdf((BEST - np.asarray(MEAN)) / np.sqrt(np.asarray(VARIANCE)))
    np.testing.assert_allclose(got, want, rtol=1e-12)


def test_lower_confidence_bound_is_the_negated_bound() -> None:
    got = lower_confidence_bound(MEAN, VARIANCE, beta=4.0)
    # LCB = μ_c − √β σ_c, returned negated so that larger is better
    want = -(np.asarray(MEAN) - 2.0 * np.sqrt(np.asarray(VARIANCE)))
    np.testing.assert_allclose(got, want, rtol=1e-12)


def test_lower_confidence_bound_ignores_best() -> None:
    acquisition = functools.partial(lower_confidence_bound, beta=1.0)
    np.testing.assert_array_equal(
        acquisition(MEAN, VARIANCE, 0.0), acquisition(MEAN, VARIANCE, 10.0)
    )


def test_expected_improvement_is_finite_at_zero_variance() -> None:
    mean = jnp.array([0.0, 1.0, 0.25])
    variance = jnp.zeros(3)
    np.testing.assert_array_equal(
        expected_improvement(mean, variance, BEST), [0.25, 0.0, 0.0]
    )
    # the gradient in μ_c is −1 where it improves, 0 where it does not (at the
    # tie μ_c = c⋆, JAX's maximum splits it, −½)
    grad = jax.grad(lambda m: jnp.sum(expected_improvement(m, variance, BEST)))(mean)
    np.testing.assert_array_equal(grad, [-1.0, 0.0, -0.5])
    grad_var = jax.grad(lambda v: jnp.sum(expected_improvement(mean, v, BEST)))(
        variance
    )
    assert bool(jnp.all(jnp.isfinite(grad_var)))


def test_probability_of_improvement_is_a_step_at_zero_variance() -> None:
    got = probability_of_improvement(jnp.array([0.0, 1.0]), jnp.zeros(2), BEST)
    np.testing.assert_array_equal(got, [1.0, 0.0])


def test_negative_round_off_in_the_variance_is_clipped() -> None:
    got = expected_improvement(jnp.array([0.0]), jnp.array([-1e-18]), BEST)
    np.testing.assert_array_equal(got, [0.25])


def test_expected_improvement_has_no_cancellation_far_from_the_best() -> None:
    # γ = −30: (c⋆ − μ) Φ(γ) + σ φ(γ) cancels to garbage; σ (γ Φ + φ) stays ≥ 0
    got = expected_improvement(jnp.array([30.0]), jnp.array([1.0]), 0.0)
    assert bool(jnp.all(got >= 0.0))


@pytest.mark.parametrize(
    "acquisition",
    [
        expected_improvement,
        probability_of_improvement,
        functools.partial(lower_confidence_bound, beta=2.0),
    ],
)
def test_jit_and_vmap_agree_with_eager(acquisition) -> None:
    eager = acquisition(MEAN, VARIANCE, BEST)
    jitted = jax.jit(acquisition)(MEAN, VARIANCE, BEST)
    mapped = jax.vmap(acquisition, in_axes=(0, 0, None))(
        MEAN[:, None], VARIANCE[:, None], BEST
    )
    np.testing.assert_allclose(jitted, eager, rtol=1e-14)
    np.testing.assert_allclose(mapped[:, 0], eager, rtol=1e-14)


def test_expected_improvement_gradient_matches_finite_differences() -> None:
    def total(mean):
        return jnp.sum(expected_improvement(mean, VARIANCE, BEST))

    grad = jax.grad(total)(MEAN)
    step = 1e-6
    fd = [
        (total(MEAN.at[i].add(step)) - total(MEAN.at[i].add(-step))) / (2 * step)
        for i in range(MEAN.shape[0])
    ]
    # ∂EI/∂μ_c = −Φ(γ)
    np.testing.assert_allclose(grad, fd, rtol=1e-6, atol=1e-10)
    np.testing.assert_allclose(
        grad, -norm.cdf((BEST - np.asarray(MEAN)) / np.sqrt(VARIANCE)), rtol=1e-10
    )
