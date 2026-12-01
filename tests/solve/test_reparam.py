"""Tests for `push_forward` and `sample`, a Laplace posterior in u reported in x = g(u).

The maps come from ``gauss_flows_maps.reparam`` (a test dependency; argminax
never imports it). Against the numbers of argminax 0.0.11's
``Reparametrised.push_forward`` and ``Reparametrised.sample``, the functions
agree to 1e-12; for a map without ``derivative`` the Jacobian comes from
``jax.jacfwd``; on a positive 1-D toy, mapped samples stay positive and their
mean matches Gauss–Hermite quadrature of the posterior mapped through g,
within the Monte Carlo error of the draws.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
from _harness import assert_within_stderr
from gauss_flows_maps.reparam import Reparametrised

from argminax.curvature import Laplace, gauss_newton
from argminax.solve import push_forward, sample


# --- reference numbers from argminax 0.0.11 ---
#
# Reparametrised(...).push_forward(posterior) and .sample(posterior, 4,
# key=jax.random.key(0)) on origin/main at 94c9fa2 (1 Dec 2026), before the
# class moved to gauss_flows_maps, for the posterior of `_posterior()` below.
OLD_RESULTS = {
    "exp": {
        "mode": [0.6703200460356392, 1.3498588075760032, 3.3201169227365472],
        "covariance": [
            [0.23404220036073609, -0.10329931279754082, -0.16673692293379164],
            [-0.10329931279754083, 1.2936198404484878, 0.6875227614146868],
            [-0.16673692293379164, 0.6875227614146868, 11.44396834379845],
        ],
        "draws": [
            [0.559059460249351, 0.9257405721944639, 21.124323022687015],
            [0.7789025233600225, 1.3648117748900341, 2.27243821581583],
            [1.4817504422675487, 1.8103404011139004, 3.6198396398098325],
            [0.3559615379161235, 2.5585060886918383, 0.6777445799786688],
        ],
    },
    "softplus": {
        "mode": [1.5130152523999525, 1.854355244468527, 2.463282467338031],
        "covariance": [
            [0.08388702370787997, -0.026318187148350082, -0.02310662883224689],
            [-0.026318187148350082, 0.23427348133807246, 0.06772512439246656],
            [-0.02310662883224689, 0.06772512439246654, 0.613176702711358],
        ],
        "draws": [
            [1.4440827293414977, 1.6553106065850347, 4.096677592581215],
            [1.575996614242669, 1.8606984309922798, 2.1855353388118752],
            [1.9089641346956157, 2.0333056151953373, 2.5303599944933697],
            [1.304510824747287, 2.26934081878336, 1.5174503795212178],
        ],
    },
    "sigmoid": {
        "mode": [0.006561699437740209, 0.8722125840582953, 1.8426239174950876],
        "covariance": [
            [0.7516841765843966, -0.16763107033759184, -0.08005369875441924],
            [-0.1676310703375919, 1.0606683343545555, 0.16678329545545595],
            [-0.08005369875441924, 0.16678329545545595, 0.8213620866745104],
        ],
        "draws": [
            [-0.20706177505270773, 0.4035962724188309, 2.7740043844562905],
            [0.18927825761025296, 0.8856668200442699, 1.4720872724701746],
            [0.9852929952813656, 1.2208560934404207, 1.9177113515122324],
            [-0.6874202255648993, 1.5949159913231798, 0.01980858131362817],
        ],
    },
}

TRANSFORMS = [
    Reparametrised("exp"),
    Reparametrised("softplus", lower=1.0),
    Reparametrised("sigmoid", lower=-2.0, upper=3.0),
]


def _posterior() -> Laplace:
    """A correlated posterior in u over three parameters."""
    mode = jnp.array([-0.4, 0.3, 1.2])
    precision = jnp.array([[2.0, 0.3, 0.1], [0.3, 1.5, -0.2], [0.1, -0.2, 1.0]])
    operator = lx.MatrixLinearOperator(precision, lx.positive_semidefinite_tag)
    return Laplace(mode, operator)


class _Triangular(eqx.Module):
    """x = (u₀, u₁ + u₀², u₂ + sin u₁): a bijection that is not elementwise."""

    def forward(self, u):
        return jnp.stack([u[0], u[1] + u[0] ** 2, u[2] + jnp.sin(u[1])])

    def inverse(self, x):
        first = x[0]
        second = x[1] - first**2
        return jnp.stack([first, second, x[2] - jnp.sin(second)])


class _WithoutDerivative(eqx.Module):
    """An elementwise map that hides its ``derivative``, so J_g comes by jacfwd."""

    inner: Reparametrised

    def forward(self, u):
        return self.inner.forward(u)

    def inverse(self, x):
        return self.inner.inverse(x)


# --- against argminax 0.0.11 ---


@pytest.mark.parametrize("reparam", TRANSFORMS, ids=lambda r: r.transform)
def test_push_forward_equals_the_old_method(reparam) -> None:
    expected = OLD_RESULTS[reparam.transform]
    physical = push_forward(reparam, _posterior())
    mode = jnp.asarray(expected["mode"])
    covariance = jnp.asarray(expected["covariance"])
    assert jnp.allclose(physical.mode, mode, rtol=1e-12, atol=0.0)
    computed = physical.covariance().as_matrix()
    assert jnp.allclose(computed, covariance, rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("reparam", TRANSFORMS, ids=lambda r: r.transform)
def test_sample_equals_the_old_method(reparam) -> None:
    expected = jnp.asarray(OLD_RESULTS[reparam.transform]["draws"])
    draws = sample(reparam, _posterior(), 4, key=jax.random.key(0))
    assert draws.shape == (4, 3)
    assert jnp.allclose(draws, expected, rtol=1e-12, atol=1e-15)


# --- a map without derivative ---


def test_push_forward_without_derivative_uses_the_full_jacobian() -> None:
    posterior = _posterior()
    reparam = _Triangular()
    physical = push_forward(reparam, posterior)
    u0, u1, _ = posterior.mode
    # J_g = ∂g/∂u at û, by hand
    jacobian = jnp.array(
        [[1.0, 0.0, 0.0], [2.0 * u0, 1.0, 0.0], [0.0, jnp.cos(u1), 1.0]]
    )
    covariance_u = posterior.covariance().as_matrix()
    # Σ_x∣y = J_g Σ_u∣y J_gᵀ
    expected = jacobian @ covariance_u @ jacobian.T
    computed = physical.covariance().as_matrix()
    assert jnp.allclose(computed, expected, rtol=1e-10, atol=0.0)
    assert jnp.allclose(physical.mode, reparam.forward(posterior.mode))
    assert lx.is_positive_semidefinite(physical.precision)


@pytest.mark.parametrize("reparam", TRANSFORMS, ids=lambda r: r.transform)
def test_jacfwd_path_agrees_with_derivative_path(reparam) -> None:
    posterior = _posterior()
    by_derivative = push_forward(reparam, posterior).covariance().as_matrix()
    hidden = _WithoutDerivative(reparam)
    by_jacobian = push_forward(hidden, posterior).covariance().as_matrix()
    assert jnp.allclose(by_jacobian, by_derivative, rtol=1e-10, atol=0.0)


def test_sample_applies_a_non_elementwise_map_per_draw() -> None:
    posterior = _posterior()
    reparam = _Triangular()
    draws = sample(reparam, posterior, 5, key=jax.random.key(2))
    unconstrained = posterior.sample(5, key=jax.random.key(2))
    expected = jnp.stack([reparam.forward(u) for u in unconstrained])
    assert jnp.allclose(draws, expected, rtol=1e-12, atol=0.0)


def test_push_forward_runs_under_jit() -> None:
    posterior = _posterior()
    reparam = _Triangular()

    @jax.jit
    def covariance(mode):
        moved = Laplace(mode, posterior.precision)
        return push_forward(reparam, moved).covariance().as_matrix()

    eager = push_forward(reparam, posterior).covariance().as_matrix()
    assert jnp.allclose(covariance(posterior.mode), eager, rtol=1e-12)


# --- a positive 1-D toy ---


def _positive_toy():
    """One emission rate x = exp(u) > 0, measured once near zero."""
    reparam = Reparametrised("exp")
    measurement, noise, prior_mean, prior_sd = 0.3, 0.2, jnp.log(0.5), 1.0

    def residuals(u, args):
        # r(u) = ((y − exp(u))/σ, (u − μ)/τ)
        return (measurement - reparam.forward(u)) / noise, (u - prior_mean) / prior_sd

    # û from a few Newton steps on the scalar cost
    u = jnp.array([prior_mean])
    cost_gradient = jax.grad(
        lambda v: 0.5 * sum(jnp.sum(r**2) for r in residuals(v, None))
    )
    for _ in range(50):
        hessian = jax.hessian(
            lambda v: 0.5 * sum(jnp.sum(r**2) for r in residuals(v, None))
        )(u)
        u = u - jnp.linalg.solve(hessian, cost_gradient(u))
    return reparam, gauss_newton(residuals, u)


def test_mapped_samples_are_positive_and_match_quadrature() -> None:
    reparam, posterior = _positive_toy()
    draws = sample(reparam, posterior, 20_000, key=jax.random.key(0))
    assert draws.shape == (20_000, 1)
    assert jnp.all(draws > 0.0)
    # E[g(u)] under N(û, Ŝᵤ), by 40-point Gauss–Hermite quadrature
    mode = float(posterior.mode[0])
    spread = float(jnp.sqrt(posterior.covariance().as_matrix()[0, 0]))
    nodes, weights = np.polynomial.hermite_e.hermegauss(40)
    exact = np.sum(weights * np.exp(mode + spread * nodes)) / np.sqrt(2.0 * np.pi)
    # within the Monte Carlo error of the draws (4 standard errors)
    assert_within_stderr(draws[:, 0], jnp.asarray(exact))


def test_push_forward_is_the_linearisation() -> None:
    reparam, posterior = _positive_toy()
    physical = push_forward(reparam, posterior)
    slope = reparam.derivative(posterior.mode)
    # x̂ = g(û), Ŝₓ = g′(û)² Ŝᵤ
    assert jnp.allclose(physical.mode, reparam.forward(posterior.mode))
    expected = slope[0] ** 2 * posterior.covariance().as_matrix()
    assert jnp.allclose(physical.covariance().as_matrix(), expected, rtol=1e-10)
    assert lx.is_positive_semidefinite(physical.precision)


def test_push_forward_is_poor_near_the_bound() -> None:
    """The reason the docstring prefers mapped samples near the bound."""
    reparam, posterior = _positive_toy()
    physical = push_forward(reparam, posterior)
    draws = sample(reparam, posterior, 20_000, key=jax.random.key(1))
    linear_draws = physical.sample(20_000, key=jax.random.key(1))
    # the linearised Gaussian puts mass below zero; the mapped draws never do
    assert jnp.mean(linear_draws < 0.0) > 0.0
    assert jnp.all(draws > 0.0)
