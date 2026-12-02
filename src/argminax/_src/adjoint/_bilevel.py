"""The gradient of an outer loss through a minimiser: one bilevel problem."""

from __future__ import annotations

from collections.abc import Callable

import equinox as eqx
import jax
import jax.tree_util as jtu
import optimistix as optx
from jaxtyping import Array, Float, PyTree

from argminax.exceptions import ValidationError


__all__ = [
    "BilevelSolution",
    "hypergradient",
]


class BilevelSolution(eqx.Module):
    """The outer loss, its hypergradient and the inner minimum, with the solve's status.

        value = L(ẑ, ν),   gradient = dL/dν,   z_hat = ẑ = argmin_z 𝒥(z; ν)

    Attributes:
        value: L(ẑ, ν), a scalar.
        gradient: dL/dν, with the structure of ν.
        z_hat: ẑ, with the structure of z0.
        result: The ``optx.RESULTS`` of the inner solve. Anything but
            ``optx.RESULTS.successful`` means the solve stopped before it
            converged, and ``gradient`` is then the adjoint's estimate at a
            point that is not a minimum.
    """

    value: Float[Array, ""]
    gradient: PyTree
    z_hat: PyTree
    result: optx.RESULTS


def _check_hessian_vector_product(
    inner: Callable[[PyTree, PyTree], Float[Array, ""]],
    z0: PyTree,
    nu: PyTree,
) -> None:
    """Raise `ValidationError` unless ``inner`` has a Hessian-vector product at z0.

    The implicit adjoint solves with ∂²_zz 𝒥 through forward-over-reverse
    products. JAX reports a reverse-only custom derivative inside them (the
    ``custom_vjp`` of diffrax's ``RecursiveCheckpointAdjoint``) only when the
    product is lowered, not when it is traced, so the check lowers it on the
    shapes of z0 and ν: no evaluation and no XLA compile. Lowering on shapes
    also works when the call is itself being traced under ``jit``.
    """
    dynamic, static = eqx.partition((z0, nu), eqx.is_array)
    shapes = jtu.tree_map(
        lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype), dynamic
    )

    def hessian_vector_product(arrays: PyTree) -> PyTree:
        point, hyperparameters = eqx.combine(arrays, static)
        gradient = lambda z: jax.grad(inner)(z, hyperparameters)
        # (∂²_zz 𝒥) v at z, with v = z: forward mode over the gradient
        return jax.jvp(gradient, (point,), (point,))[1]

    try:
        jax.jit(hessian_vector_product).lower(shapes)
    except TypeError as error:
        msg = (
            "'inner' has no Hessian-vector product (forward mode over its "
            "gradient), which the implicit adjoint needs. The usual cause is a "
            "reverse-only adjoint inside the cost, such as diffrax's default "
            "RecursiveCheckpointAdjoint: integrate the ODE with "
            "diffrax.DirectAdjoint, or pass adjoint=KStep(...), which needs no "
            f"Hessian. JAX said: {error}"
        )
        raise ValidationError(msg) from error


def hypergradient(
    outer: Callable[[PyTree, PyTree], Float[Array, ""]],
    inner: Callable[[PyTree, PyTree], Float[Array, ""]],
    solver: optx.AbstractMinimiser,
    z0: PyTree,
    nu: PyTree,
    *,
    adjoint: optx.AbstractAdjoint | None = None,
    max_steps: int = 256,
    throw: bool = True,
) -> BilevelSolution:
    """The value and gradient of an outer loss through the minimiser of an inner cost.

        ẑ(ν) = argmin_z 𝒥(z; ν),   dL/dν = ∂_ν L − (∂²_zν 𝒥)ᵀ (∂²_zz 𝒥)⁻¹ ∂_z L

    𝒥(z; ν) is the inner cost (``inner``), L(z, ν) the outer loss
    (``outer``), z ∈ ℝ^D_z the inner unknowns and ν ∈ ℝ^D_ν the
    hyperparameters (a prior scale, an error variance, a penalty weight), both
    any pytree. At the minimum ∂_z 𝒥(ẑ; ν) = 0, and the implicit function
    theorem gives dẑ/dν = −(∂²_zz 𝒥)⁻¹ ∂²_zν 𝒥, so the whole gradient costs
    one linear solve with the inner Hessian, by Hessian-vector products,
    whatever D_ν is.

    Algorithm:
        1. With an ``optx.ImplicitAdjoint`` (the default), check by lowering
           on shapes that 𝒥 has a Hessian-vector product at z0, before any
           solve.
        2. Solve ẑ = argmin_z 𝒥(z; ν) with ``optx.minimise`` and ``adjoint``.
        3. Evaluate L(ẑ, ν) and differentiate it with respect to ν by
           ``jax.value_and_grad``; the adjoint carries the gradient through
           the solve.

    The formula holds at a stationary point, so the error of the gradient is
    of the order of the inner gradient norm at ẑ: tighten ``solver``'s
    tolerances before trusting a hypergradient. For the same reason an
    implicit adjoint refuses ``throw=False``: at a point where the solve gave
    up, its gradient is not an approximation of dL/dν but an arbitrary value
    (on ridge regression stopped after two BFGS steps it is exactly zero).
    A singular or indefinite inner Hessian (a flat direction, a saddle)
    breaks the adjoint solve; `argminax.adjoint.safe_implicit_adjoint` with a
    lineax solver that suits the Hessian is the remedy. For a solver stopped early, pass
    ``adjoint=KStep(k)`` with ``throw=False``: it differentiates the last k
    updates and needs no Hessian, and its gradient is a truncated series of
    the implicit one, with a relative error of order ρᵏ when one update
    contracts by ρ near ẑ.

    The function is pure and traceable: jit it at the top, with ``outer``,
    ``inner``, ``solver`` and ``adjoint`` static.

    Args:
        outer: The outer loss L(z, ν), a scalar.
        inner: The inner cost 𝒥(z; ν), a scalar, in optimistix's
            ``fn(y, args)`` form with ν as ``args``.
        solver: The optimistix minimiser for ẑ.
        z0: The starting point of the inner solve, a pytree of arrays.
        nu: The hyperparameters ν, a pytree of floating-point arrays.
        adjoint: How the gradient goes through the solve. ``None`` is
            ``optx.ImplicitAdjoint()``; `KStep`, `OneStep` and
            `safe_implicit_adjoint` are argminax's alternatives.
        max_steps: Maximum number of steps of the inner solve.
        throw: Whether a solve that fails (did not converge within
            ``max_steps``) raises, as in ``optx.minimise``. Pass ``False``
            for a solver stopped early on purpose, with an adjoint that
            differentiates the iterates (`KStep`, `OneStep`), and read
            ``result`` of the returned solution.

    Returns:
        A `BilevelSolution`: ``value`` is L(ẑ, ν), a scalar; ``gradient`` is
        dL/dν, with the structure of ``nu``; ``z_hat`` is ẑ, with the
        structure of ``z0``; and ``result`` is the inner solve's
        ``optx.RESULTS``.

    Raises:
        ValidationError: If ``max_steps`` is not a positive integer; if the
            adjoint is implicit and ``throw`` is ``False``; or if the adjoint
            is implicit and ``inner`` has no Hessian-vector product at ``z0``
            (the usual cause is a reverse-only ODE adjoint in the cost, such
            as diffrax's ``RecursiveCheckpointAdjoint``).

    Examples:
        Ridge regression with penalty e^ν: ẑ = (AᵀA + e^ν I)⁻¹ Aᵀb, and the
        outer loss is a held-out misfit. The hypergradient matches the
        closed form dL/dν = −e^ν (Cẑ − d)ᵀ C (AᵀA + e^ν I)⁻¹ ẑ:

        >>> import jax.numpy as jnp
        >>> import optimistix as optx
        >>> from argminax.adjoint import hypergradient
        >>> A = jnp.array([[1.0, 0.5], [0.2, 1.0], [0.3, -0.4]])
        >>> b = jnp.array([1.0, -0.5, 0.3])
        >>> C = jnp.array([[0.7, -0.2]])
        >>> d = jnp.array([0.4])
        >>> def cost(z, log_penalty):
        ...     misfit = A @ z - b
        ...     return 0.5 * misfit @ misfit + 0.5 * jnp.exp(log_penalty) * z @ z
        >>> def held_out(z, log_penalty):
        ...     misfit = C @ z - d
        ...     return 0.5 * misfit @ misfit
        >>> solution = hypergradient(
        ...     held_out,
        ...     cost,
        ...     optx.BFGS(rtol=1e-12, atol=1e-12),
        ...     jnp.zeros(2),
        ...     jnp.array(0.0),
        ... )
        >>> solution.result == optx.RESULTS.successful
        Array(True, dtype=bool)
        >>> solution.value.shape, solution.gradient.shape, solution.z_hat.shape
        ((), (), (2,))
        >>> z_hat = solution.z_hat
        >>> hessian = A.T @ A + jnp.eye(2)
        >>> sensitivity = -jnp.linalg.solve(hessian, z_hat)
        >>> bool(jnp.allclose(solution.gradient, (C @ z_hat - d) @ C @ sensitivity))
        True

        A cost with a reverse-only derivative is refused before the solve:

        >>> import jax
        >>> @jax.custom_vjp
        ... def reverse_only(z):
        ...     return z
        >>> def backward(_, cotangent):
        ...     return (reverse_only(cotangent),)
        >>> reverse_only.defvjp(lambda z: (z, None), backward)
        >>> def opaque_cost(z, log_penalty):
        ...     return cost(reverse_only(z), log_penalty)
        >>> hypergradient(  # doctest: +IGNORE_EXCEPTION_DETAIL
        ...     held_out,
        ...     opaque_cost,
        ...     optx.BFGS(rtol=1e-8, atol=1e-8),
        ...     jnp.zeros(2),
        ...     jnp.array(0.0),
        ... )
        Traceback (most recent call last):
        ...
        ValidationError: 'inner' has no Hessian-vector product ...

    References:
        Blondel, M. et al. (2022). Efficient and modular implicit
        differentiation. NeurIPS 35. arXiv:2105.15183.

        Lorraine, J., Vicol, P. & Duvenaud, D. (2020). Optimizing millions of
        hyperparameters by implicit differentiation. AISTATS. arXiv:1911.02590.
    """
    if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1:
        msg = f"'max_steps' must be a positive integer, got {max_steps!r}"
        raise ValidationError(msg)
    if adjoint is None:
        adjoint = optx.ImplicitAdjoint()
    # only the implicit adjoint solves with the Hessian; KStep unrolls
    if isinstance(adjoint, optx.ImplicitAdjoint):
        if not throw:
            msg = (
                "'throw=False' needs an adjoint that differentiates the "
                "iterates, such as adjoint=KStep(k): the implicit adjoint "
                "assumes ẑ is a stationary point, and on a solve that stopped "
                "early its gradient is an arbitrary value, not an approximation"
            )
            raise ValidationError(msg)
        _check_hessian_vector_product(inner, z0, nu)

    def bilevel(
        hyperparameters: PyTree,
    ) -> tuple[Float[Array, ""], tuple[PyTree, optx.RESULTS]]:
        # ẑ(ν) = argmin_z 𝒥(z; ν)
        solution = optx.minimise(
            inner,
            solver,
            z0,
            hyperparameters,
            adjoint=adjoint,
            max_steps=max_steps,
            throw=throw,
        )
        # L(ẑ(ν), ν)
        loss = outer(solution.value, hyperparameters)
        return loss, (solution.value, solution.result)

    (value, (z_hat, result)), gradient = jax.value_and_grad(bilevel, has_aux=True)(nu)
    return BilevelSolution(value=value, gradient=gradient, z_hat=z_hat, result=result)
