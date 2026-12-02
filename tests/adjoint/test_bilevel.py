"""Tests for `hypergradient`: the gradient of an outer loss through a minimiser.

Gates (#102): on ridge regression, where ẑ(ν) is closed form, the hypergradient
of a held-out loss with respect to the log penalty matches the closed form to
1e-8 and a central difference of the whole bilevel map to 1e-5; `KStep` on
gradient descent matches within its truncation bound; an inner cost without a
Hessian-vector product raises `ValidationError` before the solve; the solution
carries the inner solve's `optx.RESULTS`, and an implicit adjoint refuses
``throw=False``; the whole call jits, and z0 and ν may be pytrees.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import optimistix as optx
import pytest
from _harness import assert_grad_matches_fd

from argminax import ValidationError
from argminax.adjoint import BilevelSolution, KStep, hypergradient


# 𝒥(z; ν) = ½‖Az − b‖² + ½ e^ν ‖z‖²,  L(z) = ½‖Cz − d‖²
DESIGN = jnp.array(
    [[1.0, 0.5, 0.0], [0.2, 1.0, -0.3], [0.3, -0.4, 0.8], [0.1, 0.0, 0.6]]
)
TARGET = jnp.array([1.0, -0.5, 0.3, 0.7])
HELD_OUT_DESIGN = jnp.array([[0.7, -0.2, 0.4], [0.1, 0.9, -0.5]])
HELD_OUT_TARGET = jnp.array([0.4, -0.1])
LOG_PENALTY = jnp.array(-0.3)
TIGHT = optx.BFGS(rtol=1e-13, atol=1e-13)


def _ridge(z, log_penalty):
    misfit = DESIGN @ z - TARGET
    return 0.5 * misfit @ misfit + 0.5 * jnp.exp(log_penalty) * z @ z


def _held_out(z, log_penalty):
    del log_penalty
    misfit = HELD_OUT_DESIGN @ z - HELD_OUT_TARGET
    return 0.5 * misfit @ misfit


def _closed_form(log_penalty):
    # H = AᵀA + e^ν I,  ẑ = H⁻¹ Aᵀb,  dẑ/dν = −e^ν H⁻¹ ẑ
    penalty = jnp.exp(log_penalty)
    hessian = DESIGN.T @ DESIGN + penalty * jnp.eye(3)
    z_hat = jnp.linalg.solve(hessian, DESIGN.T @ TARGET)
    sensitivity = -penalty * jnp.linalg.solve(hessian, z_hat)
    # dL/dν = (Cẑ − d)ᵀ C dẑ/dν
    residual = HELD_OUT_DESIGN @ z_hat - HELD_OUT_TARGET
    return z_hat, residual @ HELD_OUT_DESIGN @ sensitivity


def _converged(log_penalty, solver=TIGHT, max_steps=256):
    solution = optx.minimise(
        _ridge, solver, jnp.zeros(3), log_penalty, max_steps=max_steps
    )
    return solution.result == optx.RESULTS.successful


# --- closed form and finite differences ---


def test_matches_the_ridge_closed_form():
    assert _converged(LOG_PENALTY)
    solution = hypergradient(_held_out, _ridge, TIGHT, jnp.zeros(3), LOG_PENALTY)
    assert solution.result == optx.RESULTS.successful
    value, gradient, z_hat = solution.value, solution.gradient, solution.z_hat
    expected_z, expected_gradient = _closed_form(LOG_PENALTY)
    assert jnp.allclose(z_hat, expected_z, rtol=1e-10, atol=1e-12)
    assert jnp.allclose(value, _held_out(expected_z, LOG_PENALTY), rtol=1e-10)
    assert jnp.abs(gradient - expected_gradient) < 1e-8


def test_matches_a_central_difference_of_the_bilevel_map():
    def bilevel(log_penalty):
        return hypergradient(_held_out, _ridge, TIGHT, jnp.zeros(3), log_penalty).value

    gradient = hypergradient(
        _held_out, _ridge, TIGHT, jnp.zeros(3), LOG_PENALTY
    ).gradient
    eps = 1e-5
    # central difference, truncation O(ε²) plus rounding O(ε_mach / ε)
    finite = (bilevel(LOG_PENALTY + eps) - bilevel(LOG_PENALTY - eps)) / (2 * eps)
    assert jnp.abs(gradient - finite) < 1e-5 * jnp.maximum(1.0, jnp.abs(finite))
    assert_grad_matches_fd(bilevel, LOG_PENALTY, eps=1e-5, rtol=1e-5)


def test_outer_loss_that_depends_on_nu_adds_its_partial():
    # L(z, ν) = ½‖Cz − d‖² + ν², so dL/dν gains ∂_ν L = 2ν
    def outer(z, log_penalty):
        return _held_out(z, log_penalty) + log_penalty**2

    gradient = hypergradient(outer, _ridge, TIGHT, jnp.zeros(3), LOG_PENALTY).gradient
    expected = _closed_form(LOG_PENALTY)[1] + 2 * LOG_PENALTY
    assert jnp.abs(gradient - expected) < 1e-8


def test_kstep_on_gradient_descent_is_within_its_truncation_bound():
    # Φ(z) = z − η ∇𝒥 contracts by ρ = max |1 − η λᵢ(H)| near ẑ, and KStep's
    # dẑ/dν is the implicit one truncated after k terms of its Neumann series,
    # so |error| ≤ ρᵏ ‖∂_z L‖ ‖dẑ/dν‖ (the bound in the docstring)
    penalty = jnp.exp(LOG_PENALTY)
    hessian = DESIGN.T @ DESIGN + penalty * jnp.eye(3)
    eigenvalues = jnp.linalg.eigvalsh(hessian)
    step = 2.0 / (eigenvalues[0] + eigenvalues[-1])
    contraction = jnp.max(jnp.abs(1.0 - step * eigenvalues))
    k = 8
    solver = optx.GradientDescent(learning_rate=step, rtol=1e-13, atol=1e-13)
    assert _converged(LOG_PENALTY, solver, max_steps=2000)
    solution = hypergradient(
        _held_out,
        _ridge,
        solver,
        jnp.zeros(3),
        LOG_PENALTY,
        adjoint=KStep(k=k),
        max_steps=2000,
        throw=False,
    )
    assert solution.result == optx.RESULTS.successful
    gradient = solution.gradient
    z_hat, expected = _closed_form(LOG_PENALTY)
    outer_gradient = HELD_OUT_DESIGN.T @ (HELD_OUT_DESIGN @ z_hat - HELD_OUT_TARGET)
    sensitivity = -penalty * jnp.linalg.solve(hessian, z_hat)
    bound = contraction**k * jnp.linalg.norm(outer_gradient)
    bound = bound * jnp.linalg.norm(sensitivity)
    assert jnp.abs(gradient - expected) <= bound + 1e-10
    # the bound is not vacuous: KStep is close, and not exact
    assert bound < 1e-2 * jnp.abs(expected)


# --- convergence status ---


def test_kstep_reports_a_solve_stopped_early():
    # two BFGS steps at tolerance 1e-12 cannot converge: the status says so
    solution = hypergradient(
        _held_out,
        _ridge,
        TIGHT,
        jnp.zeros(3),
        LOG_PENALTY,
        adjoint=KStep(k=2),
        max_steps=2,
        throw=False,
    )
    assert solution.result != optx.RESULTS.successful
    assert jnp.isfinite(solution.gradient)


@pytest.mark.parametrize(
    "adjoint", [None, optx.ImplicitAdjoint()], ids=["default", "implicit"]
)
def test_implicit_adjoint_refuses_throw_false(adjoint):
    # stopped after two steps, the implicit gradient is exactly zero against a
    # converged −0.15: it assumes a stationary point, so the call is refused
    with pytest.raises(ValidationError, match="'throw=False'"):
        hypergradient(
            _held_out,
            _ridge,
            TIGHT,
            jnp.zeros(3),
            LOG_PENALTY,
            adjoint=adjoint,
            max_steps=2,
            throw=False,
        )


# --- validation ---


@jax.custom_vjp
def _reverse_only(z):
    return z


def _reverse_only_forward(z):
    return z, None


def _reverse_only_backward(_, cotangent):
    # a backward pass that is itself reverse-only, as diffrax's
    # RecursiveCheckpointAdjoint is: forward mode over it fails
    return (_reverse_only(cotangent),)


_reverse_only.defvjp(_reverse_only_forward, _reverse_only_backward)


def _reverse_only_ridge(z, log_penalty):
    return _ridge(_reverse_only(z), log_penalty)


def test_reverse_only_inner_cost_raises_before_the_solve():
    calls = []

    def counting_ridge(z, log_penalty):
        calls.append(None)
        return _reverse_only_ridge(z, log_penalty)

    with pytest.raises(ValidationError, match="RecursiveCheckpointAdjoint"):
        hypergradient(_held_out, counting_ridge, TIGHT, jnp.zeros(3), LOG_PENALTY)
    # only the check traced the cost (once, under jax.grad); no solve ran
    assert len(calls) == 1


def test_reverse_only_inner_cost_raises_under_jit():
    @jax.jit
    def call(log_penalty):
        return hypergradient(
            _held_out, _reverse_only_ridge, TIGHT, jnp.zeros(3), log_penalty
        )

    with pytest.raises(ValidationError, match="Hessian-vector product"):
        call(LOG_PENALTY)


def test_reverse_only_inner_cost_is_accepted_by_kstep():
    # KStep unrolls the last updates and needs no Hessian
    solution = hypergradient(
        _held_out,
        _reverse_only_ridge,
        TIGHT,
        jnp.zeros(3),
        LOG_PENALTY,
        adjoint=KStep(k=2),
    )
    assert jnp.isfinite(solution.gradient)


@pytest.mark.parametrize("max_steps", [0, -1, 2.5, True])
def test_rejects_a_bad_max_steps(max_steps):
    with pytest.raises(ValidationError, match="'max_steps'"):
        hypergradient(
            _held_out, _ridge, TIGHT, jnp.zeros(3), LOG_PENALTY, max_steps=max_steps
        )


# --- transforms and pytrees ---


def test_jit_of_the_whole_call_agrees_with_eager():
    def call(log_penalty):
        return hypergradient(_held_out, _ridge, TIGHT, jnp.zeros(3), log_penalty)

    eager = call(LOG_PENALTY)
    jitted = jax.jit(call)(LOG_PENALTY)
    assert isinstance(jitted, BilevelSolution)
    assert jitted.result == eager.result
    for field in ("value", "gradient", "z_hat"):
        actual, expected = getattr(jitted, field), getattr(eager, field)
        assert jnp.allclose(actual, expected, rtol=1e-12, atol=1e-14)


def test_jit_with_a_cost_that_closes_over_traced_data():
    """The Hessian check lowers a cost whose design matrix is an outer tracer."""

    def call(design, log_penalty):
        def ridge(z, log_penalty):
            misfit = design @ z - TARGET
            return 0.5 * misfit @ misfit + 0.5 * jnp.exp(log_penalty) * z @ z

        return hypergradient(_held_out, ridge, TIGHT, jnp.zeros(3), log_penalty)

    jitted = jax.jit(call)(DESIGN, LOG_PENALTY)
    _, expected = _closed_form(LOG_PENALTY)
    assert jitted.result == optx.RESULTS.successful
    assert jnp.allclose(jitted.gradient, expected, rtol=1e-8)


def test_pytree_unknowns_and_hyperparameters():
    # z = {"head": z₁, "tail": z₂,₃}, ν = {"log_penalty": ν, "shift": s}, with
    # 𝒥(z; ν) = ridge(z) + s z₁: the gradient in s is −(H⁻¹)₁ᵀ Cᵀ(Cẑ − d)
    def inner(z, nu):
        flat = jnp.concatenate([z["head"], z["tail"]])
        return _ridge(flat, nu["log_penalty"]) + nu["shift"] * z["head"][0]

    def outer(z, nu):
        flat = jnp.concatenate([z["head"], z["tail"]])
        return _held_out(flat, nu["log_penalty"])

    z0 = {"head": jnp.zeros(1), "tail": jnp.zeros(2)}
    nu = {"log_penalty": LOG_PENALTY, "shift": jnp.array(0.0)}
    solution = jax.jit(lambda nu: hypergradient(outer, inner, TIGHT, z0, nu))(nu)
    value, gradient, z_hat = solution.value, solution.gradient, solution.z_hat
    assert jax.tree.structure(gradient) == jax.tree.structure(nu)
    assert jax.tree.structure(z_hat) == jax.tree.structure(z0)
    expected_z, expected_log_penalty = _closed_form(LOG_PENALTY)
    assert jnp.allclose(
        jnp.concatenate([z_hat["head"], z_hat["tail"]]), expected_z, rtol=1e-10
    )
    assert jnp.abs(gradient["log_penalty"] - expected_log_penalty) < 1e-8
    # dẑ/ds = −H⁻¹ e₁, so dL/ds = −(Cẑ − d)ᵀ C H⁻¹ e₁
    hessian = DESIGN.T @ DESIGN + jnp.exp(LOG_PENALTY) * jnp.eye(3)
    residual = HELD_OUT_DESIGN @ expected_z - HELD_OUT_TARGET
    direction = jnp.linalg.solve(hessian, jnp.eye(3)[0])
    expected_shift = -(residual @ HELD_OUT_DESIGN @ direction)
    assert jnp.abs(gradient["shift"] - expected_shift) < 1e-8
    assert value.shape == ()
