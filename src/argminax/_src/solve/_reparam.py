"""A Laplace posterior in an unconstrained u, reported in x = g(u) through any map.

`push_forward` linearises the posterior through g and `sample` maps draws
through it. The map is any object with ``forward`` and ``inverse`` (the
`Reparametrisation` protocol), such as ``gauss_flows_maps.reparam``'s
``Reparametrised`` for a positive or bounded state, or a trained flow.
"""

from __future__ import annotations

from typing import Protocol

import jax
import lineax as lx
from jaxtyping import Array, Float, PRNGKeyArray

from argminax._src.curvature import Laplace


__all__ = [
    "Reparametrisation",
    "push_forward",
    "sample",
]


_PSD = frozenset({lx.symmetric_tag, lx.positive_semidefinite_tag})


class Reparametrisation(Protocol):
    """A map x = g(u) from an unconstrained u onto the state x, with its inverse.

    u has the shape of x and is the control the solver iterates on: write the
    cost 𝒥 in u (the residuals call `forward` on it), solve and build the
    posterior in u, then report it in x with `push_forward` or `sample`. An
    averaging kernel or degrees of freedom computed from the posterior in u
    are those of u, not of x.

    A map may also have an elementwise ``derivative(u)`` returning g′(u), the
    diagonal of J_g = ∂x/∂u; `push_forward` then uses it instead of
    differentiating `forward`. The maps for a positive or bounded state
    (exp, softplus and sigmoid with bounds) live in ``gauss_flows_maps.reparam``,
    whose ``Reparametrised`` has a ``derivative``; argminax does not depend on
    gauss_flows_maps, and any object with these two methods will do.

    Examples:
        A positive state by softplus, written as a plain class:

        >>> import jax
        >>> import jax.numpy as jnp
        >>> class Positive:
        ...     def forward(self, u):
        ...         return jax.nn.softplus(u)
        ...
        ...     def inverse(self, x):
        ...         return x + jnp.log(-jnp.expm1(-x))
        >>> positive = Positive()
        >>> x = positive.forward(jnp.array([-3.0, 0.0, 3.0]))
        >>> bool(jnp.allclose(positive.inverse(x), jnp.array([-3.0, 0.0, 3.0])))
        True
    """

    def forward(self, u: Float[Array, "*state"]) -> Float[Array, "*state"]:
        """Map the unconstrained u to the state x = g(u)."""
        ...

    def inverse(self, x: Float[Array, "*state"]) -> Float[Array, "*state"]:
        """Map the state x back to u = g⁻¹(x)."""
        ...


def push_forward(reparam: Reparametrisation, posterior: Laplace) -> Laplace:
    """Linearise a posterior in u into one in x = g(u).

        x̂ = g(û),   Λ_x∣y = J_g⁻ᵀ Λ_u∣y J_g⁻¹,   J_g = ∂g/∂u at û

    so that Σ_x∣y ≈ J_g Σ_u∣y J_gᵀ, with Λ_u∣y the posterior precision in u
    and Λ_x∣y the one in x. When ``reparam`` has an elementwise
    ``derivative``, J_g = diag(g′(û)); otherwise J_g comes from
    ``jax.jacfwd(reparam.forward)`` and is factored once by LU. Accurate only
    where J_g is nearly constant across the posterior width, which fails near
    a bound; there, use `sample`.

    Args:
        reparam: The map g, with ``forward`` and ``inverse``, and optionally an
            elementwise ``derivative``.
        posterior: The posterior 𝒩(û, Λ_u∣y⁻¹) in u.

    Returns:
        The linearised posterior in x, with the same solver strategy.

    Examples:
        At û = 0 the softplus slope is g′(0) = ½, so Λ_x∣y = 4 Λ_u∣y:

        >>> import jax
        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> from argminax.curvature import Laplace
        >>> from argminax.solve import push_forward
        >>> class Positive:
        ...     def forward(self, u):
        ...         return jax.nn.softplus(u)
        ...
        ...     def inverse(self, x):
        ...         return x + jnp.log(-jnp.expm1(-x))
        >>> precision = lx.MatrixLinearOperator(
        ...     jnp.eye(2), lx.positive_semidefinite_tag
        ... )
        >>> posterior = Laplace(jnp.zeros(2), precision)
        >>> physical = push_forward(Positive(), posterior)
        >>> bool(jnp.allclose(physical.mode, jnp.log(2.0)))
        True
        >>> bool(jnp.allclose(physical.precision.as_matrix(), 4.0 * jnp.eye(2)))
        True
    """
    derivative = getattr(reparam, "derivative", None)
    if derivative is not None:
        # g′(û), the diagonal of J_g
        slope = derivative(posterior.mode)

        def physical_precision(
            vector: Float[Array, "*state"],
        ) -> Float[Array, "*state"]:
            # J_g⁻¹ v
            whitened = vector / slope
            # Λ_u∣y J_g⁻¹ v
            curved = posterior.precision.mv(whitened)
            # J_g⁻ᵀ Λ_u∣y J_g⁻¹ v
            return curved / slope

    else:
        # J_g = ∂g/∂u at û, shape (*state, *state)
        jacobian = jax.jacfwd(reparam.forward)(posterior.mode)
        structure = posterior.precision.in_structure()
        jacobian_operator = lx.PyTreeLinearOperator(jacobian, structure)
        # factor J_g once; every product below reuses the factor and its
        # transpose
        solver = lx.LU()
        factor = solver.init(jacobian_operator, {})
        transposed_factor, _ = solver.transpose(factor, {})
        transposed_operator = jacobian_operator.T

        def physical_precision(
            vector: Float[Array, "*state"],
        ) -> Float[Array, "*state"]:
            # J_g⁻¹ v
            whitened = lx.linear_solve(
                jacobian_operator, vector, solver, state=factor
            ).value
            # Λ_u∣y J_g⁻¹ v
            curved = posterior.precision.mv(whitened)
            # J_g⁻ᵀ Λ_u∣y J_g⁻¹ v
            solution = lx.linear_solve(
                transposed_operator, curved, solver, state=transposed_factor
            )
            return solution.value

    structure = posterior.precision.in_structure()
    precision = lx.FunctionLinearOperator(physical_precision, structure, _PSD)
    # x̂ = g(û)
    physical_mode = reparam.forward(posterior.mode)
    return Laplace(physical_mode, precision, posterior.solver)


def sample(
    reparam: Reparametrisation,
    posterior: Laplace,
    n: int,
    *,
    key: PRNGKeyArray,
) -> Float[Array, " member *state"]:
    """Draw from the posterior in u and map the draws to x = g(u).

        x⁽ᵉ⁾ = g(u⁽ᵉ⁾),   u⁽ᵉ⁾ ~ 𝒩(û, Λ_u∣y⁻¹)

    Exact for the Gaussian in u, and every draw lies in the image of g (for a
    bounded map, it respects the bound). g is applied to one draw at a time.

    Args:
        reparam: The map g, with ``forward`` and ``inverse``.
        posterior: The posterior 𝒩(û, Λ_u∣y⁻¹) in u.
        n: Number of draws.
        key: Random key.

    Returns:
        The draws x⁽ᵉ⁾ in x, shape (n, *x̂.shape).

    Examples:
        Every draw of a positive state stays positive, however wide the
        posterior in u:

        >>> import jax
        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> from argminax.curvature import Laplace
        >>> from argminax.solve import sample
        >>> class Positive:
        ...     def forward(self, u):
        ...         return jnp.exp(u)
        ...
        ...     def inverse(self, x):
        ...         return jnp.log(x)
        >>> precision = lx.MatrixLinearOperator(
        ...     0.01 * jnp.eye(2), lx.positive_semidefinite_tag
        ... )
        >>> posterior = Laplace(jnp.zeros(2), precision)
        >>> draws = sample(Positive(), posterior, 100, key=jax.random.key(0))
        >>> draws.shape
        (100, 2)
        >>> bool(jnp.all(draws > 0.0))
        True
    """
    # u⁽ᵉ⁾ ~ 𝒩(û, Λ_u∣y⁻¹)
    unconstrained = posterior.sample(n, key=key)
    # x⁽ᵉ⁾ = g(u⁽ᵉ⁾), one draw at a time, since g sees one state (a flow
    # need not broadcast over a leading axis)
    return jax.vmap(reparam.forward)(unconstrained)
